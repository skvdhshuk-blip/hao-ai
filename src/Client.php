<?php

declare(strict_types=1);

namespace HaoAi;

use HaoAi\Model\DeepSeek;
use HaoAi\Model\ModelLimitResolver;
use HaoAi\Model\ProviderType;
use HaoAi\Provider\AnthropicProvider;
use HaoAi\Provider\ApiErrorException;
use HaoAi\Provider\GeminiProvider;
use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\OpenAiChatProvider;
use HaoAi\Provider\OpenAiProvider;
use HaoAi\Provider\ProviderMessageAdapter;
use Symfony\Contracts\HttpClient\HttpClientInterface;

/** One explicit model connection. No global settings or conversation state. */
final class Client
{
    private readonly LlmProvider $transport;
    private readonly string $type;

    /** A custom LlmProvider owns its own transport configuration and credentials. */
    public function __construct(
        string|LlmProvider $provider,
        private readonly string $model,
        string $apiKey = '',
        ?string $baseUrl = null,
        ?int $maxTokens = null,
        ?bool $thinkingEnabled = null,
        int $thinkingBudget = 10000,
        array $headers = [],
        ?HttpClientInterface $httpClient = null,
        int $idleTimeoutSeconds = 60,
        bool $oauthBearer = false,
    ) {
        if (trim($model) === '') {
            throw new \InvalidArgumentException('A model name is required.');
        }
        if (($maxTokens !== null && $maxTokens < 1) || $idleTimeoutSeconds < 1) {
            throw new \InvalidArgumentException('Output and idle timeout limits must be positive.');
        }
        if ($provider instanceof LlmProvider) {
            $this->transport = $provider;
            $this->type = 'custom';

            return;
        }
        if (strtolower(trim($provider)) === 'deepseek') {
            $baseUrl = DeepSeek::endpoint($baseUrl);
            $provider = ProviderType::OPENAI_CHAT;
            $thinkingEnabled ??= true;
        }
        $this->type = ProviderType::normalizeExplicit($provider)
            ?? throw new \InvalidArgumentException('A provider name is required.');
        if ($oauthBearer && $this->type !== ProviderType::ANTHROPIC) {
            throw new \InvalidArgumentException('OAuth bearer mode requires the Anthropic provider.');
        }
        $limits = ModelLimitResolver::resolve($this->type, $model, $maxTokens, null, null, null);
        $options = [
            'apiKey' => $apiKey,
            'model' => $model,
            'maxTokens' => $limits['max_tokens'],
            'thinkingEnabled' => $thinkingEnabled ?? false,
            'thinkingBudget' => $thinkingBudget,
            'headers' => $headers,
            'httpClient' => $httpClient,
            'idleTimeoutSeconds' => $idleTimeoutSeconds,
        ];
        if ($baseUrl !== null) {
            $options['baseUrl'] = $baseUrl;
        }
        $this->transport = match ($this->type) {
            ProviderType::ANTHROPIC => new AnthropicProvider(...$options, oauthBearer: $oauthBearer),
            ProviderType::OPENAI => new OpenAiProvider(...$options),
            ProviderType::OPENAI_CHAT => new OpenAiChatProvider(...$options),
            ProviderType::GEMINI => new GeminiProvider(...$options),
        };
    }

    public function complete(string|ModelRequest $input, ?callable $shouldAbort = null): ModelResponse
    {
        $stream = $this->stream($input, $shouldAbort);
        foreach ($stream as $_) {
            // Complete and streaming calls must agree on deltas, tools and usage.
        }

        return $stream->getReturn();
    }

    /**
     * Emits text_delta, thinking_delta, tool_call, usage, then final.
     * @return \Generator<int, ModelEvent, mixed, ModelResponse>
     */
    public function stream(string|ModelRequest $input, ?callable $shouldAbort = null): \Generator
    {
        $request = is_string($input)
            ? new ModelRequest([['role' => 'user', 'content' => $input]])
            : $input;
        $processor = new StreamProcessor();
        $pending = [];
        $processor->setOnModelEvent(static function (ModelEvent $event) use (&$pending): void {
            $pending[] = $event;
        });

        $cancelled = false;
        $abort = static function () use ($shouldAbort, &$cancelled): bool {
            return $cancelled = $cancelled || ($shouldAbort && $shouldAbort());
        };
        if (! $abort()) {
            $messages = (new ProviderMessageAdapter())->adapt($request->messages, $this->type === ProviderType::ANTHROPIC);
            foreach ($this->transport->streamMessages(
                $request->systemBlocks(), $messages, $request->tools, shouldAbort: $abort,
            ) as $event) {
                if ($abort()) {
                    break;
                }
                $processor->processEvent($event);
                // One terminal frame can close several interleaved tool calls.
                foreach ($pending as $part) {
                    yield $part;
                    if ($abort()) {
                        break 2;
                    }
                }
                $pending = [];
            }
        }
        if (! $abort() && ! $processor->hasFinalMessageEvent()) {
            throw new ApiErrorException('Stream ended before the model finished its reply.', 'protocol_error');
        }

        $usage = Usage::fromArray($processor->getUsage());
        $usageReported = $processor->getUsage() !== [];
        $model = $processor->getModel() ?: $this->model;
        $calls = $cancelled ? [] : array_values($processor->getIndexedToolCalls());
        $message = $processor->toAssistantMessage();
        if ($cancelled) {
            $message['content'] = array_values(array_filter(
                $message['content'], static fn (array $block) => $block['type'] !== 'tool_use',
            ));
        }
        $response = new ModelResponse(
            text: $processor->getAccumulatedText(),
            thinking: $processor->getAccumulatedThinking(),
            toolCalls: $calls,
            finishReason: $cancelled ? 'cancelled' : match ($processor->getStopReason()) {
                'tool_use' => 'tool_calls',
                'max_tokens' => 'length',
                null, 'end_turn', 'stop_sequence' => $calls === [] ? 'stop' : 'tool_calls',
                default => $processor->getStopReason(),
            },
            usage: $usage,
            estimatedCost: $usageReported ? $usage->estimatedCost($this->type, $model) : null,
            model: $model,
            message: $message,
            id: $processor->getMessageId(),
            usageReported: $usageReported,
        );
        yield new ModelEvent('usage', usage: $usage);
        yield new ModelEvent('final', response: $response);

        return $response;
    }

    /** @return array<string,string> */
    public function getLastRateLimitHeaders(): array
    {
        return $this->transport->getLastRateLimitHeaders();
    }
}
