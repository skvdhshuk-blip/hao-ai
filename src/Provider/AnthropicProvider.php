<?php

declare(strict_types=1);

namespace HaoAi\Provider;

use HaoAi\Model\ProviderType;
use HaoAi\Model\ModelCatalog;
use Symfony\Contracts\HttpClient\HttpClientInterface;

/** Anthropic Messages API streaming provider. */
class AnthropicProvider extends StreamingProvider
{
    protected const TYPE = ProviderType::ANTHROPIC;
    private ?string $effort = null;

    public function __construct(
        string $apiKey,
        string $model,
        string $baseUrl = 'https://api.anthropic.com',
        int $maxTokens = 16384,
        private readonly string $apiVersion = '2023-06-01',
        bool $thinkingEnabled = false,
        int $thinkingBudget = 10000,
        ?HttpClientInterface $httpClient = null,
        ?ProviderSettings $settingsManager = null,
        int $idleTimeoutSeconds = 60,
        float $streamPollTimeoutSeconds = 1.0,
        ?callable $timeProvider = null,
        private bool $oauthBearer = false,
        array $headers = [],
    ) {
        parent::__construct(
            $apiKey, $model, $baseUrl, $maxTokens, $thinkingEnabled, $thinkingBudget, $httpClient,
            $settingsManager, $idleTimeoutSeconds, $streamPollTimeoutSeconds, $timeProvider, $headers,
        );
    }

    public function withApiKey(string $apiKey): static
    {
        $provider = parent::withApiKey($apiKey);
        $provider->oauthBearer = $this->resolveOauthBearer();
        $provider->effort = $this->resolveAdaptiveEffort();

        return $provider;
    }

    /**
     * Map thinkingBudget / effort_level into adaptive effort tiers.
     *
     * @return 'low'|'medium'|'high'|'max'
     */
    private function resolveAdaptiveEffort(): string
    {
        $explicit = $this->settingsManager?->getEffortLevel() ?? $this->effort;
        if (is_string($explicit) && in_array($explicit, ['low', 'medium', 'high', 'max'], true)) {
            return $explicit;
        }

        $budget = $this->resolveThinkingBudget();
        if ($budget >= 32000) {
            return 'max';
        }
        if ($budget >= 16000) {
            return 'high';
        }
        if ($budget >= 8000) {
            return 'medium';
        }

        return 'low';
    }

    private function resolveOauthBearer(): bool
    {
        if ($this->settingsManager) {
            return $this->settingsManager->isOauthBearer();
        }

        return $this->oauthBearer;
    }

    /**
     * Build the request headers for one /v1/messages call.
     *
     * OAuth access tokens (Claude Pro/Max subscriptions) must be sent as
     * `Authorization: Bearer <token>` with the `oauth-2025-04-20` beta flag;
     * plain API keys keep the `x-api-key` header. The beta flag is merged
     * with the prompt-caching flag rather than replacing it.
     */
    private function buildRequestHeaders(): array
    {
        $betaFeatures = ['prompt-caching-2024-07-31'];
        $headers = [];

        if ($this->resolveOauthBearer()) {
            $headers['Authorization'] = 'Bearer ' . $this->resolveApiKey();
            $betaFeatures[] = 'oauth-2025-04-20';
        } else {
            $headers['x-api-key'] = $this->resolveApiKey();
        }

        $headers['anthropic-version'] = $this->apiVersion;
        $headers['anthropic-beta'] = implode(',', $betaFeatures);
        $headers['content-type'] = 'application/json';
        $headers['accept'] = 'text/event-stream';

        // Caller-supplied headers (e.g. Copilot gateway requirements) win
        // over the hardcoded defaults, but never over the auth headers.
        return RequestHeaders::mergeCustom($headers, $this->resolveCustomHeaders());
    }

    protected function doStreamMessages(
        array $systemPrompt,
        array $messages,
        array $tools,
        ?callable $onRawEvent,
        ?callable $shouldAbort,
    ): \Generator {
        $baseUrl = $this->resolveBaseUrl();
        $payload = [
            'model' => $this->resolveModel(),
            'max_tokens' => $this->resolveMaxTokens(),
            'system' => $systemPrompt,
            'messages' => $this->stripForeignThoughtSignatures($messages),
            'stream' => true,
        ];

        $thinkingEnabled = $this->resolveThinkingEnabled();
        if ($thinkingEnabled) {
            if (ModelCatalog::requiresAdaptiveThinking($this->resolveModel())) {
                $payload['thinking'] = ['type' => 'adaptive'];
                $payload['output_config'] = [
                    'effort' => $this->resolveAdaptiveEffort(),
                ];
            } else {
                $thinkingBudget = $this->resolveThinkingBudget();
                $payload['thinking'] = [
                    'type' => 'enabled',
                    'budget_tokens' => $thinkingBudget,
                ];
                $payload['max_tokens'] = max($this->resolveMaxTokens(), $thinkingBudget + 4096);
            }
        }

        $tools = $this->normalizeToolsForProvider($tools, $baseUrl);

        if (count($tools) > 0) {
            $toolsWithCache = $tools;
            $lastIdx = count($toolsWithCache) - 1;
            $toolsWithCache[$lastIdx]['cache_control'] = ['type' => 'ephemeral'];
            $payload['tools'] = $toolsWithCache;
        }

        $currentEvent = null;
        $currentDataLines = [];
        $currentDataBytes = 0;
        $parse = function (string $line) use (&$currentEvent, &$currentDataLines, &$currentDataBytes, $onRawEvent): array {
            return $this->processSseLine($line, $currentEvent, $currentDataLines, $currentDataBytes, $onRawEvent);
        };

        $finished = yield from $this->streamHttp(
            rtrim($baseUrl, '/').'/v1/messages',
            $this->buildRequestHeaders(),
            $payload,
            $parse,
            $shouldAbort,
        );
        if (! $finished) {
            return;
        }

        $event = $this->emitCurrentEvent($currentEvent, $currentDataLines, $currentDataBytes, $onRawEvent);
        if ($event !== null && (! $shouldAbort || ! $shouldAbort())) {
            yield $event;
        }
    }

    /**
     * @param array<int, string> $currentDataLines
     */
    private function processSseLine(
        string $line,
        ?string &$currentEvent,
        array &$currentDataLines,
        int &$currentDataBytes,
        ?callable $onRawEvent,
    ): array {
        $events = [];

        if (str_starts_with($line, 'event:')) {
            $pendingEvent = $this->emitCurrentEvent($currentEvent, $currentDataLines, $currentDataBytes, $onRawEvent);
            if ($pendingEvent !== null) {
                $events[] = $pendingEvent;
            }

            $currentEvent = trim(substr($line, 6));
            return $events;
        }

        if (str_starts_with($line, 'data:')) {
            $dataLine = substr($line, 5);
            if (str_starts_with($dataLine, ' ')) {
                $dataLine = substr($dataLine, 1);
            }
            $nextBytes = $currentDataBytes + strlen($dataLine) + ($currentDataLines === [] ? 0 : 1);
            if ($nextBytes > self::MAX_SSE_LINE_BYTES) {
                throw new \LengthException(
                    "SSE event exceeded ".self::MAX_SSE_LINE_BYTES.' bytes',
                );
            }
            $currentDataLines[] = $dataLine;
            $currentDataBytes = $nextBytes;

            return $events;
        }

        if ($line === '') {
            $event = $this->emitCurrentEvent($currentEvent, $currentDataLines, $currentDataBytes, $onRawEvent);
            if ($event !== null) {
                $events[] = $event;
            }

            return $events;
        }

        return $events;
    }

    /**
     * @param array<int, string> $currentDataLines
     */
    private function emitCurrentEvent(
        ?string &$currentEvent,
        array &$currentDataLines,
        int &$currentDataBytes,
        ?callable $onRawEvent,
    ): ?StreamEvent {
        if ($currentEvent === null || $currentDataLines === []) {
            $currentEvent = null;
            $currentDataLines = [];
            $currentDataBytes = 0;

            return null;
        }

        $event = new StreamEvent(
            $currentEvent,
            StreamEvent::decodeSseData(implode("\n", $currentDataLines), 'Anthropic'),
        );

        if ($currentEvent === 'error') {
            $errorMsg = $event->data['error']['message'] ?? 'Unknown API error';
            $errorType = $event->data['error']['type'] ?? 'unknown';
            throw new ApiErrorException($errorMsg, $errorType);
        }

        if ($onRawEvent) {
            $onRawEvent($event);
        }

        $currentEvent = null;
        $currentDataLines = [];
        $currentDataBytes = 0;

        return $event;
    }

    private function normalizeToolsForProvider(array $tools, string $baseUrl): array
    {
        if (! $this->isZaiAnthropicEndpoint($baseUrl)) {
            return $tools;
        }

        // Z.ai's Anthropic-compatible endpoint currently returns an empty stream
        // when WebFetch is advertised in the tool list, even if the model never
        // selects it. Exclude that single tool so the rest of the coding stack
        // stays usable on glm-* models.
        return array_values(array_filter(
            $tools,
            fn (array $tool): bool => ($tool['name'] ?? null) !== 'WebFetch',
        ));
    }

    private function isZaiAnthropicEndpoint(string $baseUrl): bool
    {
        return str_contains(strtolower(trim($baseUrl)), 'api.z.ai/api/anthropic');
    }

    /**
     * Remove Gemini-specific thought_signature metadata when replaying
     * cross-provider conversation history to Anthropic.
     *
     * @param array<int, array<string, mixed>> $messages
     * @return array<int, array<string, mixed>>
     */
    private function stripForeignThoughtSignatures(array $messages): array
    {
        foreach ($messages as $messageIndex => $message) {
            if (($message['role'] ?? null) !== 'assistant' || ! is_array($message['content'] ?? null)) {
                continue;
            }
            foreach ($message['content'] as $blockIndex => $block) {
                if (is_array($block) && array_key_exists('thought_signature', $block)) {
                    unset($messages[$messageIndex]['content'][$blockIndex]['thought_signature']);
                }
            }
        }

        return $messages;
    }

    protected function shouldRetry(\Throwable $e, int $attempt): bool
    {
        if ($attempt >= $this->maxRetries) {
            return false;
        }

        if ($e instanceof ApiErrorException) {
            return in_array($e->getErrorType(), [
                'overloaded_error',
                'rate_limit_error',
                'api_error',
                'stream_timeout',
            ], true) || $this->isRateLimitMessage($e->getMessage());
        }

        if ($e instanceof \Symfony\Contracts\HttpClient\Exception\TimeoutExceptionInterface) {
            return true;
        }
        if ($e instanceof \Symfony\Contracts\HttpClient\Exception\TransportExceptionInterface) {
            return true;
        }

        return false;
    }

    protected function getRetryDelay(int $attempt, \Throwable $e): float
    {
        $retryAfter = $this->lastRateLimitHeaders['retry-after'] ?? null;
        if ($retryAfter !== null && $retryAfter !== '' && is_numeric($retryAfter)) {
            return max(0.0, min((float) $retryAfter, 120));
        }

        if ($e instanceof ApiErrorException
            && ($e->getErrorType() === 'rate_limit_error' || $this->isRateLimitMessage($e->getMessage()))) {
            return RetryDelay::withJitter(min(2 ** $attempt, 30), 30);
        }

        return RetryDelay::withJitter(min(2 ** $attempt, 10), 10);
    }

    private function isRateLimitMessage(string $message): bool
    {
        $normalized = strtolower($message);

        return str_contains($normalized, 'rate limit')
            || str_contains($normalized, 'too many requests')
            || str_contains($normalized, '[1302]');
    }
}
