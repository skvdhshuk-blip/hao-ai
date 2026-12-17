<?php

declare(strict_types=1);

namespace HaoAi\Provider;

use HaoAi\Http\BoundedResponseBodyReader;
use HaoAi\Http\BoundedSseLineBuffer;
use HaoAi\Model\ProviderType;
use Symfony\Component\HttpClient\HttpClient;
use Symfony\Contracts\HttpClient\Exception\TransportExceptionInterface;
use Symfony\Contracts\HttpClient\HttpClientInterface;
use Symfony\Contracts\HttpClient\ResponseInterface;

/** Shared request lifetime for the three built-in streaming protocols. */
abstract class StreamingProvider implements ApiKeyAwareProvider
{
    protected const MAX_SSE_LINE_BYTES = 4 * 1024 * 1024;
    protected const MAX_ERROR_BODY_BYTES = 64 * 1024;
    protected const TYPE = '';
    protected const LABEL = '';

    protected int $maxRetries = 3;
    protected array $lastRateLimitHeaders = [];
    protected array $headers;
    protected HttpClientInterface $httpClient;
    protected bool $useNativeStream;
    /** @var callable():float */
    protected $timeProvider;

    public function __construct(
        protected string $apiKey,
        protected string $model,
        protected string $baseUrl = 'https://api.openai.com',
        protected int $maxTokens = 16384,
        protected bool $thinkingEnabled = false,
        protected int $thinkingBudget = 10000,
        ?HttpClientInterface $httpClient = null,
        protected ?ProviderSettings $settingsManager = null,
        protected readonly int $idleTimeoutSeconds = 60,
        protected readonly float $streamPollTimeoutSeconds = 1.0,
        ?callable $timeProvider = null,
        array $headers = [],
    ) {
        $this->useNativeStream = $httpClient === null && static::TYPE === ProviderType::OPENAI_CHAT;
        if (! $this->useNativeStream) {
            $this->httpClient = $httpClient ?? HttpClient::create(['timeout' => 300, 'max_duration' => 600]);
        }
        $this->timeProvider = $timeProvider ?? static fn (): float => microtime(true);
        $this->headers = RequestHeaders::sanitize($headers);
    }

    public function withSettingsManager(ProviderSettings $settingsManager): static
    {
        $provider = clone $this;
        $provider->settingsManager = $settingsManager;
        $provider->lastRateLimitHeaders = [];

        return $provider;
    }

    /** Freeze all request options before replacing a run's credential. */
    public function withApiKey(string $apiKey): static
    {
        $provider = clone $this;
        $provider->apiKey = $apiKey;
        $provider->model = $this->resolveModel();
        $provider->baseUrl = $this->resolveBaseUrl();
        $provider->maxTokens = $this->resolveMaxTokens();
        $provider->thinkingEnabled = $this->resolveThinkingEnabled();
        $provider->thinkingBudget = $this->resolveThinkingBudget();
        $provider->headers = $this->resolveCustomHeaders();
        $provider->settingsManager = null;
        $provider->lastRateLimitHeaders = [];

        return $provider;
    }

    public function getLastRateLimitHeaders(): array
    {
        return $this->lastRateLimitHeaders;
    }

    protected function resolveModel(): string
    {
        return $this->settingsManager?->getModel() ?: $this->model;
    }

    protected function resolveBaseUrl(): string
    {
        return $this->settingsManager?->getBaseUrl() ?: $this->baseUrl;
    }

    protected function resolveMaxTokens(): int
    {
        return $this->settingsManager?->getMaxTokens() ?? $this->maxTokens;
    }

    protected function resolveThinkingEnabled(): bool
    {
        return $this->settingsManager?->isThinkingEnabled() ?? $this->thinkingEnabled;
    }

    protected function resolveThinkingBudget(): int
    {
        return $this->settingsManager?->getThinkingBudget() ?? $this->thinkingBudget;
    }

    protected function resolveCustomHeaders(): array
    {
        return RequestHeaders::sanitize($this->settingsManager?->getHeaders() ?: $this->headers);
    }

    protected function resolveApiKey(): string
    {
        $key = $this->settingsManager?->getApiKey() ?: $this->apiKey;
        if (trim($key) === '') {
            throw new \RuntimeException('API key is required for provider type "'.static::TYPE.'" before provider request.');
        }

        if (strpbrk($key, "\r\n") !== false) {
            throw new \InvalidArgumentException('API keys cannot contain a line break.');
        }

        return $key;
    }

    public function streamMessages(
        array $systemPrompt,
        array $messages,
        array $tools,
        ?callable $onRawEvent = null,
        ?callable $shouldAbort = null,
    ): \Generator {
        $attempt = 0;
        while (true) {
            $this->lastRateLimitHeaders = [];
            if ($shouldAbort && $shouldAbort()) {
                return;
            }
            $committed = false;
            try {
                foreach ($this->doStreamMessages($systemPrompt, $messages, $tools, $onRawEvent, $shouldAbort) as $event) {
                    // A content block may already have triggered a real tool. Never replay it.
                    $committed = $committed || $event->commitsResponseState();
                    yield $event;
                }

                return;
            } catch (\Throwable $error) {
                if ($shouldAbort && $shouldAbort()) {
                    return;
                }
                if ($committed || ! $this->shouldRetry($error, ++$attempt)) {
                    if ($error instanceof TransportExceptionInterface) {
                        throw new ApiErrorException(
                            'Network transport error while streaming '.static::LABEL.'response: '.$error->getMessage(),
                            'transport_error',
                            previous: $error,
                        );
                    }
                    throw $error;
                }
                $remaining = (int) ($this->getRetryDelay($attempt, $error) * 1_000_000);
                while ($remaining > 0) {
                    if ($shouldAbort && $shouldAbort()) {
                        return;
                    }
                    $step = $shouldAbort ? min(100_000, $remaining) : $remaining;
                    usleep($step);
                    $remaining -= $step;
                }
            }
        }
    }

    abstract protected function doStreamMessages(
        array $systemPrompt,
        array $messages,
        array $tools,
        ?callable $onRawEvent,
        ?callable $shouldAbort,
    ): \Generator;

    protected function shouldRetry(\Throwable $e, int $attempt): bool
    {
        if ($attempt >= $this->maxRetries) {
            return false;
        }
        if ($e instanceof ApiErrorException && $e->getErrorType() === 'protocol_error') {
            return false;
        }

        return $e instanceof TransportExceptionInterface
            || ($e instanceof ApiErrorException && in_array($e->getErrorType(), [
                'rate_limit_exceeded', 'rate_limit_error', 'server_error', 'api_error', 'stream_timeout', 'transport_error',
            ], true));
    }

    protected function getRetryDelay(int $attempt, \Throwable $e): float
    {
        $retryAfter = $this->lastRateLimitHeaders['retry-after'] ?? null;
        if (is_numeric($retryAfter)) {
            return max(0.0, min((float) $retryAfter, 120));
        }

        return RetryDelay::withJitter(min(2 ** $attempt, 10), 10);
    }

    protected function encodePayload(array $payload): string
    {
        try {
            return json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_THROW_ON_ERROR);
        } catch (\JsonException $error) {
            throw new ApiErrorException(
                'Failed to encode '.static::LABEL.'request payload: '.$error->getMessage(),
                'request_encoding_error',
                previous: $error,
            );
        }
    }

    /**
     * The protocol parser receives complete lines, including the last unterminated line.
     * A cancelled stream returns false so callers never flush an unfinished tool call.
     *
     * @param callable(string):iterable<StreamEvent> $parse
     * @return \Generator<int, StreamEvent, mixed, bool>
     */
    protected function streamHttp(
        string $url,
        array $headers,
        array $payload,
        callable $parse,
        ?callable $shouldAbort,
    ): \Generator {
        $response = $this->httpClient->request('POST', $url, [
            'headers' => $headers,
            'body' => $this->encodePayload($payload),
            'buffer' => false,
            'http_version' => '1.1',
            'verify_peer' => true,
            'verify_host' => true,
        ]);

        $finished = false;
        try {
            if ($shouldAbort && $shouldAbort()) {
                return false;
            }
            $status = $this->readHeaders($response);
            if ($status >= 400) {
                $origin = EndpointRedactor::origin((string) $response->getInfo('url'));
                // BoundedResponseBodyReader owns cancellation on this path.
                $finished = true;
                $body = trim(BoundedResponseBodyReader::read($this->httpClient, $response, self::MAX_ERROR_BODY_BYTES));
                throw $this->httpError($body, $status, $origin);
            }
            $reader = new BoundedSseLineBuffer(self::MAX_SSE_LINE_BYTES);
            $lastActivity = ($this->timeProvider)();
            foreach ($this->httpClient->stream($response, $this->streamPollTimeoutSeconds) as $chunk) {
                if ($shouldAbort && $shouldAbort()) {
                    return false;
                }
                if ($chunk->isTimeout()) {
                    if (($this->timeProvider)() - $lastActivity >= $this->idleTimeoutSeconds) {
                        throw new ApiErrorException(
                            "Streaming response stalled for more than {$this->idleTimeoutSeconds}s without new data. Retry the turn.",
                            'stream_timeout',
                        );
                    }
                    continue;
                }

                $lastActivity = ($this->timeProvider)();
                foreach ($reader->push($chunk->getContent()) as $line) {
                    foreach ($parse($line) as $event) {
                        if ($shouldAbort && $shouldAbort()) {
                            return false;
                        }
                        yield $event;
                    }
                }
            }
            if ($shouldAbort && $shouldAbort()) {
                return false;
            }
            foreach ($reader->push('', true) as $line) {
                foreach ($parse($line) as $event) {
                    if ($shouldAbort && $shouldAbort()) {
                        return false;
                    }
                    yield $event;
                }
            }
            $finished = true;

            return true;
        } catch (\LengthException $e) {
            throw new ApiErrorException(
                'Streaming SSE line exceeded the configured size limit.',
                'protocol_error',
                previous: $e,
            );
        } finally {
            if (! $finished) {
                $response->cancel();
            }
        }
    }

    private function readHeaders(ResponseInterface $response): int
    {
        $status = $response->getStatusCode();
        foreach ($response->getHeaders(false) as $name => $values) {
            $name = strtolower($name);
            if ($this->isRateLimitHeader($name)) {
                $this->lastRateLimitHeaders[$name] = $values[0] ?? '';
            }
        }

        return $status;
    }

    protected function isRateLimitHeader(string $name): bool
    {
        return str_starts_with($name, 'x-ratelimit-') || $name === 'retry-after'
            || (static::TYPE === ProviderType::ANTHROPIC && str_starts_with($name, 'anthropic-ratelimit-'));
    }

    protected function httpError(string $body, int $status, string $url): ApiErrorException
    {
        $decoded = json_decode($body, true);
        $error = $decoded['error'] ?? null;
        $type = $error['type'] ?? $error['code'] ?? null;
        $message = $error['message'] ?? $decoded['message'] ?? $error;
        if (! is_string($message)) {
            $message = $body !== '' ? $body : "HTTP {$status} returned for \"{$url}\".";
        }

        return new ApiErrorException($message, is_string($type) ? $type : 'http_error', $status);
    }
}
