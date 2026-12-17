<?php

declare(strict_types=1);

namespace HaoAi\Provider;

use HaoAi\Model\DeepSeek;
use HaoAi\Model\ProviderType;
use HaoAi\Http\BoundedSseLineBuffer;

/**
 * OpenAI Chat Completions API (/v1/chat/completions) streaming provider.
 *
 * Covers the same surface as {@see OpenAiProvider} but targets the older,
 * more widely-supported Chat Completions interface. Required for proxies
 * that haven't adopted Responses yet (aihubmix, DeepSeek, vLLM, many
 * OpenAI-compatible gateways).
 *
 * Wire differences vs. Responses:
 *   - Payload uses a flat `messages` array with roles (system/user/assistant/tool)
 *     instead of nested "input" items.
 *   - Tools are nested under `{type:'function', function:{...}}` rather than flat.
 *   - SSE frames have no `event:` line — only `data:` JSON deltas.
 *   - Tool-call streaming uses `choices[0].delta.tool_calls[]` with its own
 *     `index` namespace, which we remap onto synthesized Anthropic content
 *     block indices.
 *   - Reasoning appears as `delta.reasoning_content` (DeepSeek / some proxies).
 *   - Usage arrives on the final delta only when `stream_options.include_usage`
 *     is set; we always request it.
 */
class OpenAiChatProvider extends StreamingProvider
{
    use ChatMessageTranslator;

    protected const TYPE = ProviderType::OPENAI_CHAT;
    protected const LABEL = 'chat.completions ';

    /**
     * Public for testing — build the Chat Completions request body from the
     * caller-facing Anthropic-shaped inputs.
     */
    public function buildPayload(array $systemPrompt, array $messages, array $tools): array
    {
        $model = $this->resolveModel();
        $deepSeek = DeepSeek::isV4($model);
        $payload = [
            'model' => $model,
            'messages' => $this->translateMessages($systemPrompt, $messages, $deepSeek && $tools !== []),
            'stream' => true,
            'stream_options' => ['include_usage' => true],
            'max_tokens' => $this->resolveMaxTokens(),
        ];

        if ($tools !== []) {
            $payload['tools'] = $this->translateTools($tools);
        }

        $thinkingEnabled = $this->resolveThinkingEnabled();
        if ($deepSeek) {
            $payload['thinking'] = ['type' => $thinkingEnabled ? 'enabled' : 'disabled'];
        }

        // DeepSeek and other reasoning-capable models honour this hint;
        // models that don't understand it simply ignore the field.
        if ($thinkingEnabled) {
            $budget = $this->resolveThinkingBudget();
            if ($deepSeek) {
                $payload['reasoning_effort'] = match (true) {
                    $budget >= 32000 => 'max',
                    $budget < 4000 => 'low',
                    default => 'high',
                };
            } else {
                $payload['reasoning_effort'] = match (true) {
                    $budget >= 16000 => 'high',
                    $budget >= 4000 => 'medium',
                    default => 'low',
                };
            }
        }

        return $payload;
    }

    /**
     * Public for testing — the merged Chat Completions request headers as an
     * associative map, shared by both transports (native stream wrapper and
     * Symfony HttpClient). Custom values win same-name (case-insensitive)
     * except `Authorization`, which always stays under the auth logic.
     *
     * @return array<string, string>
     */
    public function buildRequestHeaders(): array
    {
        return RequestHeaders::mergeCustom([
            'Authorization' => 'Bearer ' . $this->resolveApiKey(),
            'Content-Type' => 'application/json',
            'Accept' => 'text/event-stream',
        ], $this->resolveCustomHeaders());
    }

    /**
     * Public for testing — request header lines ("Name: value") for the
     * native PHP stream-wrapper transport. Adds `Connection: close` unless
     * the caller already supplied a Connection header.
     *
     * @return string[]
     */
    public function buildNativeHeaderLines(): array
    {
        $headers = $this->buildRequestHeaders();

        $hasConnection = false;
        foreach ($headers as $name => $_) {
            if (strtolower((string) $name) === 'connection') {
                $hasConnection = true;
                break;
            }
        }
        if (! $hasConnection) {
            $headers['Connection'] = 'close';
        }

        $lines = [];
        foreach ($headers as $name => $value) {
            $lines[] = $name . ': ' . $value;
        }

        return $lines;
    }

    protected function debugEnabled(): bool
    {
        return false;
    }

    protected function doStreamMessages(
        array $systemPrompt,
        array $messages,
        array $tools,
        ?callable $onRawEvent,
        ?callable $shouldAbort,
    ): \Generator {
        $baseUrl = $this->resolveBaseUrl();
        $payload = $this->buildPayload($systemPrompt, $messages, $tools);

        if (! $this->useNativeStream) {
            yield from $this->doHttpClientStreamMessages(
                $baseUrl,
                $payload,
                $onRawEvent,
                $shouldAbort,
            );

            return;
        }

        $body = $this->encodePayload($payload);
        $url = rtrim($baseUrl, '/') . '/v1/chat/completions';
        $debug = $this->debugEnabled();

        // 用 PHP 原生 stream wrappers 实现 SSE 流式读取，绕开 Symfony HttpClient + Curl
        // 在某些 SSE/chunked-transfer 网关下被 16KB write-buffer 提前 close stream 的问题。
        // PHP 的 http:// wrapper 自己管 chunked decoding，对大量 SSE event 友好。
        $headers = $this->buildNativeHeaderLines();
        $ctx = stream_context_create([
            'http' => [
                'method' => 'POST',
                'header' => implode("\r\n", $headers),
                'content' => $body,
                'protocol_version' => 1.1,
                'timeout' => $this->idleTimeoutSeconds,
                'ignore_errors' => true, // 让我们自己处理 4xx/5xx
                'follow_location' => 0,
            ],
            'ssl' => [
                'verify_peer' => true,
                'verify_peer_name' => true,
            ],
        ]);

        if ($shouldAbort && $shouldAbort()) {
            return;
        }

        $lastError = null;
        set_error_handler(static function (int $severity, string $message) use (&$lastError): bool {
            $lastError = $message;

            return true;
        });
        try {
            $fp = fopen($url, 'r', false, $ctx);
        } finally {
            restore_error_handler();
        }
        if ($fp === false) {
            $origin = EndpointRedactor::origin($url);
            $detail = '';
            if (is_string($lastError) && trim($lastError) !== '') {
                $cleaned = preg_replace('/^fopen\([^)]*\):\s*/i', '', trim($lastError)) ?? trim($lastError);
                $secrets = array_values(array_filter([$this->resolveApiKey()], static fn (string $v): bool => $v !== ''));
                if ($secrets !== []) {
                    $cleaned = str_replace($secrets, '[redacted]', $cleaned);
                }
                $cleaned = str_replace([$url, $baseUrl], $origin, $cleaned);
                $cleaned = preg_replace('/\s+/', ' ', trim($cleaned)) ?? trim($cleaned);
                if ($cleaned !== '') {
                    $detail = ': '.$cleaned;
                }
            }
            throw new ApiErrorException(
                'Failed to open stream to '.$origin.$detail.'.',
                'transport_error',
            );
        }

        // 解析响应头拿状态码
        $meta = stream_get_meta_data($fp);
        $wrapperData = $meta['wrapper_data'] ?? [];
        $this->extractRateLimitHeadersFromWrapperData($wrapperData);
        $statusCode = $this->extractStatusCodeFromWrapperData($wrapperData);
        if ($debug) fwrite(STDERR, "[stream] opened, status={$statusCode}\n");

        if ($statusCode >= 400) {
            $body = stream_get_contents($fp, self::MAX_ERROR_BODY_BYTES);
            fclose($fp);
            throw $this->httpError((string) $body, $statusCode, EndpointRedactor::origin($url));
        }

        $state = new OpenAiChatTranslatorState();
        $lineReader = new BoundedSseLineBuffer(self::MAX_SSE_LINE_BYTES);
        $loopStart = ($this->timeProvider)();
        $lastActivityAt = $loopStart;
        $chunkCount = 0;
        $totalBytes = 0;
        stream_set_timeout($fp, max(1, (int) $this->streamPollTimeoutSeconds));
        $dataLines = null;

        try {
            while (!feof($fp)) {
                if ($shouldAbort && $shouldAbort()) {
                    return;
                }

                $data = fread($fp, 65536);
                if ($data === false || $data === '') {
                    // 看是 EOF 还是 timeout
                    $meta = stream_get_meta_data($fp);
                    if ($meta['timed_out'] ?? false) {
                        if (($this->timeProvider)() - $lastActivityAt >= $this->idleTimeoutSeconds) {
                            throw new ApiErrorException(
                                "Streaming response stalled for more than {$this->idleTimeoutSeconds}s without new data. Retry the turn.",
                                'stream_timeout',
                            );
                        }
                        continue;
                    }
                    if (feof($fp)) break;
                    continue;
                }

                $chunkCount++;
                $totalBytes += strlen($data);
                $lastActivityAt = ($this->timeProvider)();
                if ($debug && ($chunkCount <= 5 || $chunkCount % 50 === 0)) {
                    $elapsed = round($lastActivityAt - $loopStart, 2);
                    fwrite(STDERR, "[stream] chunk#{$chunkCount} +" . strlen($data) . "B total={$totalBytes} t={$elapsed}s\n");
                }

                foreach ($lineReader->push($data) as $line) {
                    foreach ($this->consumeSseLine($line, $dataLines, $state, $onRawEvent) as $emitted) {
                        if ($shouldAbort && $shouldAbort()) {
                            return;
                        }

                        yield $emitted;
                    }
                }
            }
            if ($debug) {
                $elapsed = round(($this->timeProvider)() - $loopStart, 2);
                fwrite(STDERR, "[stream] EOF chunks={$chunkCount} bytes={$totalBytes} t={$elapsed}s\n");
            }
        } catch (\LengthException $e) {
            throw new ApiErrorException(
                'Streaming SSE line exceeded the configured size limit.',
                'protocol_error',
                previous: $e,
            );
        } catch (\Throwable $e) {
            if ($debug) fwrite(STDERR, "[stream] EXCEPTION: " . get_class($e) . ": " . $e->getMessage() . "\n");
            if ($shouldAbort && $shouldAbort()) {
                return;
            }
            throw $e;
        } finally {
            fclose($fp);
        }

        foreach ($lineReader->push('', true) as $line) {
            foreach ($this->consumeSseLine($line, $dataLines, $state, $onRawEvent) as $emitted) {
                yield $emitted;
            }
        }

        yield from $this->consumeSseLine('', $dataLines, $state, $onRawEvent);

        // Emit deferred message_delta/stop if the server omitted a final
        // usage-only frame (some proxies stop after [DONE]).
        foreach ($this->finalizeIfNeeded($state) as $emitted) {
            yield $emitted;
        }
    }

    private function doHttpClientStreamMessages(
        string $baseUrl,
        array $payload,
        ?callable $onRawEvent,
        ?callable $shouldAbort,
    ): \Generator {
        $state = new OpenAiChatTranslatorState();
        $dataLines = null;
        $finished = yield from $this->streamHttp(
            rtrim($baseUrl, '/').'/v1/chat/completions',
            $this->buildRequestHeaders(),
            $payload,
            function (string $line) use (&$dataLines, $state, $onRawEvent): array {
                return $this->consumeSseLine($line, $dataLines, $state, $onRawEvent);
            },
            $shouldAbort,
        );
        if ($finished) {
            yield from $this->consumeSseLine('', $dataLines, $state, $onRawEvent);
            yield from $this->finalizeIfNeeded($state);
        }
    }

    /**
     * Parse the response-header lines exposed by PHP's native stream wrapper.
     *
     * @param mixed $wrapperData
     * @return array<string, string>
     */
    private function extractRateLimitHeadersFromWrapperData(mixed $wrapperData): array
    {
        if (! is_array($wrapperData)) {
            return $this->lastRateLimitHeaders;
        }

        $headers = [];
        foreach ($wrapperData as $line) {
            if (! is_string($line)) {
                continue;
            }
            $separator = strpos($line, ':');
            if ($separator === false) {
                continue;
            }

            $name = strtolower(trim(substr($line, 0, $separator)));
            if (! $this->isRateLimitHeader($name)) {
                continue;
            }

            $headers[$name] = trim(substr($line, $separator + 1));
        }

        $this->lastRateLimitHeaders = $headers;

        return $headers;
    }

    /**
     * @param mixed $wrapperData
     */
    private function extractStatusCodeFromWrapperData(mixed $wrapperData): int
    {
        if (! is_array($wrapperData)) {
            return 0;
        }

        $statusCode = 0;
        foreach ($wrapperData as $line) {
            if (is_string($line)
                && preg_match('#^HTTP/\d(?:\.\d)?\s+(\d+)#i', trim($line), $matches) === 1) {
                $statusCode = (int) $matches[1];
            }
        }

        return $statusCode;
    }

    /**
     * Parse one SSE line and emit zero or more translated events.
     *
     * Chat Completions streams are simpler than Responses: every payload
     * arrives as `data: {json}` and there is no `event:` header. The only
     * non-data line we care about is `data: [DONE]`.
     *
     * @return StreamEvent[]
     */
    private function consumeSseLine(
        string $line,
        ?string &$dataLines,
        OpenAiChatTranslatorState $state,
        ?callable $onRawEvent,
    ): array {
        if ($state->sawDone) {
            return [];
        }
        if ($line === '' && $dataLines !== null) {
            $raw = $dataLines;
            $dataLines = null;

            return $this->processSseEvent($raw, $state, $onRawEvent);
        }
        if ($line === 'data' || str_starts_with($line, 'data:')) {
            $data = substr($line, str_starts_with($line, 'data: ') ? 6 : 5);
            $separator = $dataLines === null ? '' : "\n";
            if (strlen($dataLines ?? '') + strlen($separator) + strlen($data) > self::MAX_SSE_LINE_BYTES) {
                throw new ApiErrorException('Streaming SSE event exceeded the configured size limit.', 'protocol_error');
            }
            $dataLines .= $separator.$data;
        }

        return [];
    }

    /** @return StreamEvent[] */
    private function processSseEvent(string $raw, OpenAiChatTranslatorState $state, ?callable $onRawEvent): array
    {
        if (trim($raw) === '') {
            return [];
        }
        if (trim($raw) === '[DONE]') {
            $state->sawDone = true;

            return [];
        }

        $data = StreamEvent::decodeSseData($raw, 'OpenAI Chat Completions');

        // Some proxies send errors as data payloads mid-stream.
        if (isset($data['error']) && is_array($data['error'])) {
            $message = (string) ($data['error']['message'] ?? 'Chat completions stream error');
            $errorType = (string) ($data['error']['type'] ?? $data['error']['code'] ?? 'api_error');
            throw new ApiErrorException($message, $errorType);
        }

        $events = $this->translateChunk($data, $state);

        if ($onRawEvent) {
            foreach ($events as $event) {
                $onRawEvent($event);
            }
        }

        return $events;
    }

    /**
     * @return StreamEvent[]
     */
    private function translateChunk(array $data, OpenAiChatTranslatorState $state): array
    {
        $events = [];

        if (! $state->messageStartEmitted) {
            $state->messageStartEmitted = true;
            $events[] = new StreamEvent('message_start', [
                'type' => 'message_start',
                'message' => [
                    'id' => (string) ($data['id'] ?? ''),
                    'type' => 'message',
                    'role' => 'assistant',
                    'model' => (string) ($data['model'] ?? $this->resolveModel()),
                    'content' => [],
                    'stop_reason' => null,
                    'usage' => $this->mapUsage($data['usage'] ?? []),
                ],
            ]);
        }

        $choice = $data['choices'][0] ?? null;
        if (is_array($choice)) {
            $delta = $choice['delta'] ?? [];
            if (is_array($delta)) {
                $events = array_merge($events, $this->translateDelta($delta, $state));
            }

            $finishReason = $choice['finish_reason'] ?? null;
            if (is_string($finishReason) && $finishReason !== '') {
                $state->pendingFinishReason = $finishReason;
            }
        }

        // Final usage-only frame (choices may be empty, but usage populated).
        // We intentionally do NOT finalize here — Chat Completions emits the
        // finish_reason on one chunk and the include_usage totals on a
        // separate trailing chunk, so eager finalization would race past the
        // usage data. The stream-end path in doStreamMessages() calls
        // finalizeIfNeeded() once, after both have been observed.
        if (isset($data['usage']) && is_array($data['usage'])) {
            $state->pendingUsage = $data['usage'];
        }

        return $events;
    }

    /**
     * @return StreamEvent[]
     */
    private function translateDelta(array $delta, OpenAiChatTranslatorState $state): array
    {
        $events = [];

        // Reasoning fragments. DeepSeek uses `reasoning_content`; a few
        // proxies use `reasoning` as either string or {content: "..."}.
        $reasoning = $this->extractReasoningDelta($delta);
        if ($reasoning !== '') {
            if ($state->thinkingBlockIndex === null) {
                $state->thinkingBlockIndex = $state->nextBlockIndex++;
                $events[] = new StreamEvent('content_block_start', [
                    'type' => 'content_block_start',
                    'index' => $state->thinkingBlockIndex,
                    'content_block' => ['type' => 'thinking', 'thinking' => ''],
                ]);
            }
            $events[] = new StreamEvent('content_block_delta', [
                'type' => 'content_block_delta',
                'index' => $state->thinkingBlockIndex,
                'delta' => ['type' => 'thinking_delta', 'thinking' => $reasoning],
            ]);
        }

        // Plain text content.
        $content = $delta['content'] ?? null;
        if (is_string($content) && $content !== '') {
            // Reasoning block (if any) must be closed before visible text
            // appears — mirrors Anthropic's ordering guarantee.
            if ($state->thinkingBlockIndex !== null && ! $state->thinkingBlockStopped) {
                $state->thinkingBlockStopped = true;
                $events[] = new StreamEvent('content_block_stop', [
                    'type' => 'content_block_stop',
                    'index' => $state->thinkingBlockIndex,
                ]);
            }

            if ($state->textBlockIndex === null) {
                $state->textBlockIndex = $state->nextBlockIndex++;
                $events[] = new StreamEvent('content_block_start', [
                    'type' => 'content_block_start',
                    'index' => $state->textBlockIndex,
                    'content_block' => ['type' => 'text', 'text' => ''],
                ]);
            }

            $events[] = new StreamEvent('content_block_delta', [
                'type' => 'content_block_delta',
                'index' => $state->textBlockIndex,
                'delta' => ['type' => 'text_delta', 'text' => $content],
            ]);
        }

        // Tool calls. Each stream-index slot accumulates a single tool_use
        // block. The first fragment carries id + name; subsequent fragments
        // only carry argument deltas.
        $toolCalls = $delta['tool_calls'] ?? null;
        if (is_array($toolCalls)) {
            if ($state->textBlockIndex !== null && ! $state->textBlockStopped) {
                $state->textBlockStopped = true;
                $events[] = new StreamEvent('content_block_stop', [
                    'type' => 'content_block_stop',
                    'index' => $state->textBlockIndex,
                ]);
            }
            if ($state->thinkingBlockIndex !== null && ! $state->thinkingBlockStopped) {
                $state->thinkingBlockStopped = true;
                $events[] = new StreamEvent('content_block_stop', [
                    'type' => 'content_block_stop',
                    'index' => $state->thinkingBlockIndex,
                ]);
            }

            foreach ($toolCalls as $fragment) {
                if (! is_array($fragment)) {
                    continue;
                }

                $streamIndex = (int) ($fragment['index'] ?? 0);

                if (! isset($state->toolCallBlockIndexByStreamIndex[$streamIndex])) {
                    $blockIndex = $state->nextBlockIndex++;
                    $state->toolCallBlockIndexByStreamIndex[$streamIndex] = $blockIndex;
                    $state->hasToolCall = true;
                    $events[] = new StreamEvent('content_block_start', [
                        'type' => 'content_block_start',
                        'index' => $blockIndex,
                        'content_block' => [
                            'type' => 'tool_use',
                            'id' => (string) ($fragment['id'] ?? ''),
                            'name' => (string) ($fragment['function']['name'] ?? ''),
                            'input' => new \stdClass(),
                        ],
                    ]);
                } else {
                    $blockIndex = $state->toolCallBlockIndexByStreamIndex[$streamIndex];
                }

                $argumentsDelta = $fragment['function']['arguments'] ?? null;
                if (is_string($argumentsDelta) && $argumentsDelta !== '') {
                    $events[] = new StreamEvent('content_block_delta', [
                        'type' => 'content_block_delta',
                        'index' => $blockIndex,
                        'delta' => [
                            'type' => 'input_json_delta',
                            'partial_json' => $argumentsDelta,
                        ],
                    ]);
                }
            }
        }

        return $events;
    }

    /**
     * @return StreamEvent[]
     */
    private function finalizeIfNeeded(OpenAiChatTranslatorState $state): array
    {
        if ($state->pendingFinishReasonEmitted) {
            return [];
        }

        if ($state->pendingFinishReason === null) {
            // Some compatible gateways send a complete content stream followed
            // directly by [DONE], without choices[0].finish_reason. Once a
            // visible block or tool call exists, treating that EOF as a normal
            // terminal response is safer than making AgentLoop retry (and bill
            // for) an answer that was already fully delivered. Do not invent a
            // terminal event for an empty stream: the normal incomplete-response
            // recovery path still handles that case.
            $hasDeliveredContent = $state->textBlockIndex !== null
                || $state->thinkingBlockIndex !== null
                || $state->hasToolCall;
            if (! $state->sawDone || ! $hasDeliveredContent) {
                return [];
            }

            $state->pendingFinishReason = $state->hasToolCall ? 'tool_calls' : 'stop';
        }

        $events = [];

        if ($state->thinkingBlockIndex !== null && ! $state->thinkingBlockStopped) {
            $state->thinkingBlockStopped = true;
            $events[] = new StreamEvent('content_block_stop', [
                'type' => 'content_block_stop',
                'index' => $state->thinkingBlockIndex,
            ]);
        }
        if ($state->textBlockIndex !== null && ! $state->textBlockStopped) {
            $state->textBlockStopped = true;
            $events[] = new StreamEvent('content_block_stop', [
                'type' => 'content_block_stop',
                'index' => $state->textBlockIndex,
            ]);
        }
        foreach ($state->toolCallBlockIndexByStreamIndex as $streamIndex => $blockIndex) {
            if (isset($state->toolCallBlocksClosed[$streamIndex])) {
                continue;
            }
            $state->toolCallBlocksClosed[$streamIndex] = true;
            $events[] = new StreamEvent('content_block_stop', [
                'type' => 'content_block_stop',
                'index' => $blockIndex,
            ]);
        }

        $state->pendingFinishReasonEmitted = true;

        $events[] = new StreamEvent('message_delta', [
            'type' => 'message_delta',
            'delta' => [
                'stop_reason' => $this->mapFinishReason($state->pendingFinishReason, $state->hasToolCall),
                'stop_sequence' => null,
            ],
            'usage' => $this->mapUsage($state->pendingUsage),
        ]);
        $events[] = new StreamEvent('message_stop', ['type' => 'message_stop']);

        return $events;
    }

    private function mapFinishReason(string $finishReason, bool $hasToolCall): string
    {
        return match ($finishReason) {
            'tool_calls', 'function_call' => 'tool_use',
            'length' => 'max_tokens',
            'content_filter' => 'stop_sequence',
            default => $hasToolCall ? 'tool_use' : 'end_turn',
        };
    }

    /**
     * Chat Completions providers disagree on the reasoning field:
     *   - DeepSeek: `delta.reasoning_content` (string)
     *   - OpenRouter / some proxies: `delta.reasoning` (string) or
     *     `delta.reasoning: {content: "..."}`
     */
    private function extractReasoningDelta(array $delta): string
    {
        $candidate = $delta['reasoning_content'] ?? null;
        if (is_string($candidate)) {
            return $candidate;
        }

        $candidate = $delta['reasoning'] ?? null;
        if (is_string($candidate)) {
            return $candidate;
        }
        if (is_array($candidate) && is_string($candidate['content'] ?? null)) {
            return $candidate['content'];
        }

        return '';
    }

    private function mapUsage(array $usage): array
    {
        if ($usage === []) {
            return [];
        }

        $contextInput = (int) ($usage['prompt_tokens'] ?? $usage['input_tokens'] ?? 0);
        $output = (int) ($usage['completion_tokens'] ?? $usage['output_tokens'] ?? 0);
        $cacheRead = (int) ($usage['prompt_cache_hit_tokens']
            ?? $usage['prompt_tokens_details']['cached_tokens']
            ?? 0);
        $cacheMiss = (int) ($usage['prompt_cache_miss_tokens'] ?? 0);
        $input = $cacheMiss > 0
            ? $cacheMiss
            : max(0, $contextInput - $cacheRead);
        $reasoning = (int) ($usage['completion_tokens_details']['reasoning_tokens']
            ?? $usage['reasoning_tokens']
            ?? 0);

        $mapped = [
            'input_tokens' => $input,
            'output_tokens' => $output,
        ];
        if ($reasoning > 0) {
            $mapped['thinking_tokens'] = $reasoning;
        }
        if ($cacheRead > 0) {
            $mapped['context_input_tokens'] = $contextInput;
            $mapped['cache_read_input_tokens'] = $cacheRead;
        }

        return $mapped;
    }
}
