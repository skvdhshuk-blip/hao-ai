<?php

declare(strict_types=1);

namespace HaoAi\Provider;

use HaoAi\Model\ProviderType;
use Symfony\Contracts\HttpClient\HttpClientInterface;

/**
 * Native Google Gemini REST API streaming provider.
 *
 * Targets `/v1beta/models/{model}:streamGenerateContent?alt=sse` using the
 * `x-goog-api-key` header and translates Gemini responses back into the
 * Anthropic-shaped StreamEvent contract consumed by StreamProcessor.
 */
class GeminiProvider extends StreamingProvider
{
    use GeminiMessageTranslator;

    public const DEFAULT_BASE_URL = 'https://generativelanguage.googleapis.com';

    protected const TYPE = ProviderType::GEMINI;
    protected const LABEL = 'Gemini ';

    public function __construct(
        string $apiKey,
        string $model,
        string $baseUrl = self::DEFAULT_BASE_URL,
        int $maxTokens = 16384,
        bool $thinkingEnabled = false,
        int $thinkingBudget = 10000,
        ?HttpClientInterface $httpClient = null,
        ?ProviderSettings $settingsManager = null,
        int $idleTimeoutSeconds = 60,
        float $streamPollTimeoutSeconds = 1.0,
        ?callable $timeProvider = null,
        array $headers = [],
    ) {
        parent::__construct(
            $apiKey, $model, $baseUrl, $maxTokens, $thinkingEnabled, $thinkingBudget, $httpClient,
            $settingsManager, $idleTimeoutSeconds, $streamPollTimeoutSeconds, $timeProvider, $headers,
        );
    }

    public static function endpointUrl(string $baseUrl, string $model, bool $stream = true): string
    {
        $normalizedModel = trim($model);
        if (str_starts_with($normalizedModel, 'models/')) {
            $normalizedModel = substr($normalizedModel, 7);
        }
        if ($normalizedModel === '' || strpbrk($normalizedModel, '/?#') !== false) {
            throw new \InvalidArgumentException("Invalid Gemini model identifier: {$model}");
        }

        $base = rtrim(trim($baseUrl), '/');
        if (preg_match('#/v1(?:beta|alpha)?$#i', $base) !== 1) {
            $base .= '/v1beta';
        }

        $action = $stream ? ':streamGenerateContent?alt=sse' : ':generateContent';

        return $base.'/models/'.rawurlencode($normalizedModel).$action;
    }

    public static function isGemini3OrNewer(string $model): bool
    {
        return preg_match('/^(?:models\/)?(?:gemini-[3-9]|gemma-[4-9])(?:\.|-|$)/i', trim($model)) === 1;
    }

    /**
     * @return array<string, string>
     */
    public function buildRequestHeaders(): array
    {
        return RequestHeaders::mergeCustom([
            'x-goog-api-key' => $this->resolveApiKey(),
            'content-type' => 'application/json',
            'accept' => 'text/event-stream',
        ], $this->resolveCustomHeaders());
    }

    /**
     * @param array<int, array<string, mixed>> $systemPrompt
     * @param array<int, array<string, mixed>> $messages
     * @param array<int, array<string, mixed>> $tools
     * @return array<string, mixed>
     */
    public function buildPayload(array $systemPrompt, array $messages, array $tools): array
    {
        $model = $this->resolveModel();
        $isGemini3 = self::isGemini3OrNewer($model);

        $payload = [
            'contents' => $this->translateMessages($messages, $isGemini3),
            'generationConfig' => [
                'maxOutputTokens' => $this->resolveMaxTokens(),
            ],
        ];

        $systemText = $this->extractSystemText($systemPrompt);
        if ($systemText !== '') {
            $payload['systemInstruction'] = [
                'parts' => [['text' => $systemText]],
            ];
        }

        if ($this->resolveThinkingEnabled()) {
            $payload['generationConfig']['thinkingConfig'] = $isGemini3
                ? [
                    'includeThoughts' => true,
                    'thinkingLevel' => $this->resolveThinkingLevel(),
                ]
                : [
                    'includeThoughts' => true,
                    'thinkingBudget' => $this->resolveThinkingBudget(),
                ];
        }

        if ($tools !== []) {
            $payload['tools'] = $this->translateTools($tools);
        }

        return $payload;
    }

    protected function doStreamMessages(
        array $systemPrompt,
        array $messages,
        array $tools,
        ?callable $onRawEvent,
        ?callable $shouldAbort,
    ): \Generator {
        $baseUrl = $this->resolveBaseUrl();
        $model = $this->resolveModel();
        $payload = $this->buildPayload($systemPrompt, $messages, $tools);

        $state = new GeminiTranslatorState();
        $dataLines = null;
        $finished = yield from $this->streamHttp(
            self::endpointUrl($baseUrl, $model, true),
            $this->buildRequestHeaders(),
            $payload,
            function (string $line) use (&$dataLines, $state, $onRawEvent): array {
                return $this->consumeSseLine($line, $dataLines, $state, $onRawEvent);
            },
            $shouldAbort,
        );
        if (! $finished) {
            return;
        }

        foreach ($this->consumeSseLine('', $dataLines, $state, $onRawEvent) as $event) {
            if ($shouldAbort && $shouldAbort()) {
                return;
            }
            yield $event;
        }

        foreach ($this->finalizeIfNeeded($state, $onRawEvent) as $event) {
            if ($shouldAbort && $shouldAbort()) {
                return;
            }
            yield $event;
        }
    }

    /**
     * @return StreamEvent[]
     */
    private function consumeSseLine(
        string $line,
        ?string &$dataLines,
        GeminiTranslatorState $state,
        ?callable $onRawEvent,
    ): array {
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

    /**
     * @return StreamEvent[]
     */
    private function processSseEvent(string $raw, GeminiTranslatorState $state, ?callable $onRawEvent): array
    {
        if (trim($raw) === '') {
            return [];
        }

        $data = StreamEvent::decodeSseData($raw, 'Gemini');

        if (isset($data['error']) && is_array($data['error'])) {
            $error = $data['error'];
            $message = is_string($error['message'] ?? null)
                ? $error['message']
                : 'Gemini streaming error';
            $httpCode = is_int($error['code'] ?? null) ? $error['code'] : 0;
            $errorType = $this->mapErrorType($error, $httpCode);
            throw new ApiErrorException($message, $errorType, $httpCode);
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
     * @param array<string, mixed> $data
     * @return StreamEvent[]
     */
    private function translateChunk(array $data, GeminiTranslatorState $state): array
    {
        $events = [];

        if (! $state->messageStartEmitted) {
            $state->messageStartEmitted = true;
            $events[] = new StreamEvent('message_start', [
                'type' => 'message_start',
                'message' => [
                    'id' => (string) ($data['responseId'] ?? ''),
                    'type' => 'message',
                    'role' => 'assistant',
                    'model' => (string) ($data['modelVersion'] ?? $this->resolveModel()),
                    'content' => [],
                    'stop_reason' => null,
                    'usage' => $this->mapUsage(is_array($data['usageMetadata'] ?? null) ? $data['usageMetadata'] : []),
                ],
            ]);
        }

        if (isset($data['usageMetadata']) && is_array($data['usageMetadata'])) {
            $state->pendingUsage = $data['usageMetadata'];
        }

        $candidate = $data['candidates'][0] ?? null;
        if (is_array($candidate)) {
            $parts = $candidate['content']['parts'] ?? [];
            if (is_array($parts)) {
                foreach ($parts as $part) {
                    if (is_array($part)) {
                        array_push($events, ...$this->translatePart($part, $state));
                    }
                }
            }

            $finishReason = $candidate['finishReason'] ?? null;
            if (is_string($finishReason) && $finishReason !== '') {
                $state->pendingFinishReason = $finishReason;
            }
        }

        if ($state->pendingFinishReason === null) {
            $blockReason = $data['promptFeedback']['blockReason'] ?? null;
            if (is_string($blockReason) && $blockReason !== '') {
                $state->pendingFinishReason = $blockReason;
            }
        }

        return $events;
    }

    /**
     * @param array<string, mixed> $part
     * @return StreamEvent[]
     */
    private function translatePart(array $part, GeminiTranslatorState $state): array
    {
        $events = [];
        $sig = is_string($part['thoughtSignature'] ?? null) && $part['thoughtSignature'] !== ''
            ? $part['thoughtSignature']
            : null;

        if (! empty($part['thought'])) {
            $this->closeTextBlockIfOpen($events, $state);
            if ($state->thinkingBlockIndex === null) {
                $state->thinkingBlockIndex = $state->nextBlockIndex++;
                $state->thinkingBlockStopped = false;
                $events[] = new StreamEvent('content_block_start', [
                    'type' => 'content_block_start',
                    'index' => $state->thinkingBlockIndex,
                    'content_block' => ['type' => 'thinking', 'thinking' => ''],
                ]);
            }
            $text = is_string($part['text'] ?? null) ? $part['text'] : '';
            if ($text !== '') {
                $events[] = new StreamEvent('content_block_delta', [
                    'type' => 'content_block_delta',
                    'index' => $state->thinkingBlockIndex,
                    'delta' => ['type' => 'thinking_delta', 'thinking' => $text],
                ]);
            }
            if ($sig !== null) {
                $events[] = new StreamEvent('content_block_delta', [
                    'type' => 'content_block_delta',
                    'index' => $state->thinkingBlockIndex,
                    'delta' => ['type' => 'thought_signature_delta', 'thought_signature' => $sig],
                ]);
            }

            return $events;
        }

        if (isset($part['functionCall']) && is_array($part['functionCall'])) {
            $this->closeThinkingBlockIfOpen($events, $state);
            $this->closeTextBlockIfOpen($events, $state);

            $fc = $part['functionCall'];
            $id = is_string($fc['id'] ?? null) && $fc['id'] !== ''
                ? $fc['id']
                : 'gemini_call_'.(++$state->syntheticCallCounter);
            $name = (string) ($fc['name'] ?? '');
            $args = $fc['args'] ?? null;
            if ($args === null || $args === []) {
                $argsJson = '{}';
            } else {
                $encoded = json_encode($args, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
                $argsJson = is_string($encoded) ? $encoded : '{}';
            }

            $blockIndex = $state->nextBlockIndex++;
            $state->hasFunctionCall = true;
            $contentBlock = [
                'type' => 'tool_use',
                'id' => $id,
                'name' => $name,
                'input' => new \stdClass(),
            ];
            if ($sig !== null) {
                $contentBlock['thought_signature'] = $sig;
            }
            $events[] = new StreamEvent('content_block_start', [
                'type' => 'content_block_start',
                'index' => $blockIndex,
                'content_block' => $contentBlock,
            ]);
            $events[] = new StreamEvent('content_block_delta', [
                'type' => 'content_block_delta',
                'index' => $blockIndex,
                'delta' => [
                    'type' => 'input_json_delta',
                    'partial_json' => $argsJson,
                ],
            ]);
            $events[] = new StreamEvent('content_block_stop', [
                'type' => 'content_block_stop',
                'index' => $blockIndex,
            ]);

            return $events;
        }

        if (array_key_exists('text', $part)) {
            $text = is_string($part['text'] ?? null) ? $part['text'] : '';
            if ($text === '' && $sig === null) {
                return [];
            }

            $this->closeThinkingBlockIfOpen($events, $state);
            if ($state->textBlockIndex === null) {
                $state->textBlockIndex = $state->nextBlockIndex++;
                $state->textBlockStopped = false;
                $events[] = new StreamEvent('content_block_start', [
                    'type' => 'content_block_start',
                    'index' => $state->textBlockIndex,
                    'content_block' => ['type' => 'text', 'text' => ''],
                ]);
            }
            if ($text !== '') {
                $events[] = new StreamEvent('content_block_delta', [
                    'type' => 'content_block_delta',
                    'index' => $state->textBlockIndex,
                    'delta' => ['type' => 'text_delta', 'text' => $text],
                ]);
            }
            if ($sig !== null) {
                $events[] = new StreamEvent('content_block_delta', [
                    'type' => 'content_block_delta',
                    'index' => $state->textBlockIndex,
                    'delta' => ['type' => 'thought_signature_delta', 'thought_signature' => $sig],
                ]);
            }
        }

        return $events;
    }

    /**
     * @param StreamEvent[] $events
     */
    private function closeThinkingBlockIfOpen(array &$events, GeminiTranslatorState $state): void
    {
        if ($state->thinkingBlockIndex !== null && ! $state->thinkingBlockStopped) {
            $state->thinkingBlockStopped = true;
            $events[] = new StreamEvent('content_block_stop', [
                'type' => 'content_block_stop',
                'index' => $state->thinkingBlockIndex,
            ]);
        }
    }

    /**
     * @param StreamEvent[] $events
     */
    private function closeTextBlockIfOpen(array &$events, GeminiTranslatorState $state): void
    {
        if ($state->textBlockIndex !== null && ! $state->textBlockStopped) {
            $state->textBlockStopped = true;
            $events[] = new StreamEvent('content_block_stop', [
                'type' => 'content_block_stop',
                'index' => $state->textBlockIndex,
            ]);
        }
    }

    /**
     * @return StreamEvent[]
     */
    private function finalizeIfNeeded(GeminiTranslatorState $state, ?callable $onRawEvent): array
    {
        if ($state->pendingFinishReasonEmitted || $state->pendingFinishReason === null) {
            return [];
        }

        $events = [];
        $this->closeThinkingBlockIfOpen($events, $state);
        $this->closeTextBlockIfOpen($events, $state);

        $state->pendingFinishReasonEmitted = true;

        $events[] = new StreamEvent('message_delta', [
            'type' => 'message_delta',
            'delta' => [
                'stop_reason' => $this->mapFinishReason($state->pendingFinishReason, $state->hasFunctionCall),
                'stop_sequence' => null,
            ],
            'usage' => $this->mapUsage($state->pendingUsage),
        ]);
        $events[] = new StreamEvent('message_stop', ['type' => 'message_stop']);

        if ($onRawEvent) {
            foreach ($events as $event) {
                $onRawEvent($event);
            }
        }

        return $events;
    }

    private function mapFinishReason(string $finishReason, bool $hasFunctionCall): string
    {
        return match (strtoupper($finishReason)) {
            'MAX_TOKENS' => 'max_tokens',
            'SAFETY', 'RECITATION', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'IMAGE_SAFETY' => 'stop_sequence',
            default => $hasFunctionCall ? 'tool_use' : 'end_turn',
        };
    }

    /**
     * @param array<string, mixed> $usage
     * @return array<string, int>
     */
    private function mapUsage(array $usage): array
    {
        if ($usage === []) {
            return [];
        }

        $contextInput = (int) ($usage['promptTokenCount'] ?? 0);
        $cacheRead = (int) ($usage['cachedContentTokenCount'] ?? 0);
        $input = max(0, $contextInput - $cacheRead);
        $candidates = (int) ($usage['candidatesTokenCount'] ?? 0);
        $thoughts = (int) ($usage['thoughtsTokenCount'] ?? 0);
        $output = $candidates + $thoughts;

        $mapped = [
            'input_tokens' => $input,
            'output_tokens' => $output,
        ];
        if ($thoughts > 0) {
            $mapped['thinking_tokens'] = $thoughts;
        }
        if ($cacheRead > 0) {
            $mapped['context_input_tokens'] = $contextInput;
            $mapped['cache_read_input_tokens'] = $cacheRead;
        }

        return $mapped;
    }

    private function resolveThinkingLevel(): string
    {
        $explicit = $this->settingsManager?->getEffortLevel();
        if (is_string($explicit)) {
            return match (strtolower(trim($explicit))) {
                'low' => 'LOW',
                'medium' => 'MEDIUM',
                'high', 'max' => 'HIGH',
                default => $this->thinkingLevelFromBudget(),
            };
        }

        return $this->thinkingLevelFromBudget();
    }

    private function thinkingLevelFromBudget(): string
    {
        $budget = $this->resolveThinkingBudget();

        return match (true) {
            $budget >= 16000 => 'HIGH',
            $budget >= 4000 => 'MEDIUM',
            default => 'LOW',
        };
    }

    protected function httpError(string $body, int $status, string $url): ApiErrorException
    {
        $decoded = json_decode($body, true);
        if (is_array($decoded) && array_is_list($decoded) && isset($decoded[0]['error'])) {
            $decoded = $decoded[0];
        }

        $error = is_array($decoded) && is_array($decoded['error'] ?? null) ? $decoded['error'] : [];
        $message = $error['message'] ?? (is_array($decoded) ? ($decoded['message'] ?? null) : null);
        if (! is_string($message) || $message === '') {
            $message = $body !== '' ? $body : "HTTP {$status} returned for \"{$url}\".";
        }

        return new ApiErrorException($message, $this->mapErrorType($error, $status), $status);
    }

    /**
     * @param array<string, mixed> $error
     */
    private function mapErrorType(array $error, int $status): string
    {
        if (is_string($error['type'] ?? null) && $error['type'] !== '') {
            return $error['type'];
        }

        $rpcStatus = is_string($error['status'] ?? null) ? strtoupper(trim($error['status'])) : '';

        return match (true) {
            $rpcStatus === 'RESOURCE_EXHAUSTED' || $status === 429 => 'rate_limit_error',
            in_array($rpcStatus, ['UNAVAILABLE', 'INTERNAL', 'DEADLINE_EXCEEDED', 'ABORTED'], true) || $status >= 500 => 'server_error',
            $rpcStatus === 'UNAUTHENTICATED' || $status === 401 => 'invalid_api_key',
            $rpcStatus === 'PERMISSION_DENIED' || $status === 403 => 'permission_denied',
            in_array($rpcStatus, ['INVALID_ARGUMENT', 'FAILED_PRECONDITION', 'OUT_OF_RANGE'], true) || $status === 400 => 'invalid_request_error',
            $rpcStatus !== '' => strtolower($rpcStatus),
            default => 'http_error',
        };
    }
}
