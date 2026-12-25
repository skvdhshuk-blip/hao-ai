# hao-ai

A PHP 8.1+ model client for Anthropic Messages, OpenAI Responses, Chat Completions compatible gateways, and the native Google Gemini REST API. Use it for a single reply, a live stream, or the model half of a tool-calling application.

```bash
composer require sk-wang/hao-ai:^0.2
```

## One reply

Set `OPENAI_API_KEY` and `HAO_AI_MODEL` in the calling process. The application passes credentials explicitly.

```php
<?php

use HaoAi\Client;

require 'vendor/autoload.php';

$client = new Client(
    provider: 'openai',
    model: (string) getenv('HAO_AI_MODEL'),
    apiKey: (string) getenv('OPENAI_API_KEY'),
    maxTokens: 512,
);

$reply = $client->complete('Explain a MySQL index in one sentence.');
echo $reply->text, PHP_EOL;
echo $reply->usage->outputTokens, ' output tokens', PHP_EOL;
```

| `provider` | Path appended to `baseUrl` | Usual environment variable |
| --- | --- | --- |
| `anthropic` | `/v1/messages` | `ANTHROPIC_API_KEY` |
| `openai` | `/v1/responses` | `OPENAI_API_KEY` |
| `deepseek` | `/v1/chat/completions` at `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| `openai_chat` | `/v1/chat/completions` | The key for your chosen gateway |
| `gemini` | `/v1beta/models/{model}:streamGenerateContent?alt=sse` at `https://generativelanguage.googleapis.com` | `GEMINI_API_KEY` |

For a gateway pass its base URL without the endpoint suffix. Use a key scoped to that endpoint. Custom `headers` cannot replace the authentication headers. The client reads no settings files.

## Official DeepSeek

Since v0.2.1 the `deepseek` preset uses [DeepSeek's API](https://api-docs.deepseek.com/) directly. The application supplies a DeepSeek key. Both models support tools and a 1M context window. Use `deepseek-flash` for text and images or `deepseek-v4-pro` for text.

```php
$client = new HaoAi\Client(
    provider: 'deepseek',
    model: HaoAi\Model\DeepSeek::FLASH,
    apiKey: (string) getenv('DEEPSEEK_API_KEY'),
    maxTokens: 8192,
);
echo $client->complete('Suggest an index for this query.')->text;
```

[Thinking](https://api-docs.deepseek.com/guides/thinking_mode/) defaults to high for this preset. Set `thinkingEnabled: false` to disable it. A `thinkingBudget` below 4,000 selects low and 32,000 or more selects max. When using tools, keep each complete `$reply->message` in the next request, including replies that only returned text. The adapter restores the required reasoning fields.

## Stream a reply

```php
$stream = $client->stream(
    'Give me two test cases.',
    shouldAbort: static fn (): bool => connection_aborted() !== 0,
);
foreach ($stream as $event) {
    if ($event->type === 'text_delta') {
        echo $event->text;
    }
}
$reply = $stream->getReturn();
```

`complete()` consumes the same stream. Both paths return a `ModelResponse`. Keep `$reply->message` when extending a conversation so the original block order and thinking signatures survive.

| Event | Value |
| --- | --- |
| `text_delta`, `thinking_delta` | `$event->text` contains the new fragment |
| `tool_call` | `$event->toolCall` contains the completed arguments and any parsing error |
| `usage` | `$event->usage` holds the counts for this request |
| `final` | `$event->response` is the same response returned by the generator |

Since v0.2.0, content events include the provider block index in `blockIndex`. Each tool call is emitted once when its block closes. Concurrent calls can finish out of order. `$reply->toolCalls` retains the model's original order. Use early events for display, then validate and authorize tools from the completed response before executing side effects.

`finishReason` includes `stop`, `tool_calls`, `length` and `cancelled`. Cancellation is cooperative. A cancelled reply can contain partial text and excludes tool calls, even if an earlier event announced one. Discard that reply when building the next request.

A provider must send a stop reason or a final `message_stop`. Either closes any remaining tool blocks. A stream that ends with only a usage update raises `HaoAi\Provider\ApiErrorException`. The built-in transports retry selected transient failures only before a content block or other committed response event.

`usage` exposes `inputTokens`, `outputTokens`, `cacheReadTokens`, `cacheWriteTokens` and `contextInputTokens`. Check `$reply->usageReported` to distinguish missing usage from a reported zero. The optional `estimatedCost` on the reply uses the bundled price table in USD. It is `null` when usage or a supported price is unavailable. Check your provider's invoice for actual charges.

## Request a tool call

```php
use HaoAi\ModelRequest;

$messages = [['role' => 'user', 'content' => 'Where is order 42?']];
$reply = $client->complete(new ModelRequest(
    messages: $messages,
    systemPrompt: 'Use the order tool to check the status.',
    tools: [[
        'name' => 'order_status',
        'description' => 'Look up an order by id',
        'input_schema' => [
            'type' => 'object',
            'properties' => ['id' => ['type' => 'integer']],
            'required' => ['id'],
        ],
    ]],
));

foreach ($reply->toolCalls as $call) {
    if ($call->inputError === null && $call->name === 'order_status') {
        // Validate the id and the caller's access before fetching the order.
        echo $call->id, ' requested ', $call->name, PHP_EOL;
    }
}
```

Tool execution belongs to the application. Each call carries `id`, `name`, `input`, `rawInput` and `inputError`. For automatic execution with a PHP tool registry and an in-memory agent loop, install [hao-agent-core](https://github.com/skvdhshuk-blip/hao-agent-core) and use its `HaoAiModel` adapter.

## Provider integration

A custom transport can implement `HaoAi\Provider\LlmProvider` and be passed as the `provider` argument. It owns its own credentials. The low-level contract uses system blocks, user and assistant messages, tool schemas and normalized `StreamEvent` instances. The four built-in adapters share bounded SSE parsing, cancellation, rate-limit headers and retry handling. Chat Completions uses PHP's native HTTP stream by default for chunked gateways. Inject a Symfony HTTP client for a custom transport or testing.

## Try it locally

1. Run `composer install` from the source checkout.
2. Run `php examples/client.php` for a network-free example.
3. Run `composer test` for the offline protocol matrix. Use `php examples/stream.php` only when you intend to send a live model request.

MIT license. Provider implementations and test fixtures were extracted from [hao-code](https://github.com/skvdhshuk-blip/hao-code).
