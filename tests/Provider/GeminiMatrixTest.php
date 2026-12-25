<?php

declare(strict_types=1);

namespace HaoAi\Tests\Provider;

use HaoAi\Capability\CapabilityStatus;
use HaoAi\Capability\ProviderCapabilityRegistry;
use HaoAi\Model\ModelCatalog;
use HaoAi\Model\ResolvedProviderConfig;
use HaoAi\Provider\AnthropicProvider;
use HaoAi\Provider\ApiErrorException;
use HaoAi\Provider\GeminiProvider;
use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\ProviderSettings;
use HaoAi\Provider\RequestHeaders;
use HaoAi\Provider\TextCompletion;
use Symfony\Component\HttpClient\MockHttpClient;
use Symfony\Component\HttpClient\Response\MockResponse;

final class GeminiMatrixTest extends ProviderMatrixContract
{
    protected function providerName(): string
    {
        return 'gemini';
    }

    protected function createMockProvider(string $sseFixturePath): LlmProvider
    {
        return new GeminiProvider(
            apiKey: 'test-key',
            model: 'gemini-2.5-flash',
            httpClient: self::buildMockClient($sseFixturePath),
        );
    }

    protected function createMockProviderMulti(MockHttpClient $client): LlmProvider
    {
        return new GeminiProvider(
            apiKey: 'test-key',
            model: 'gemini-2.5-flash',
            httpClient: $client,
        );
    }

    public function test_endpoint_url_normalization_and_validation(): void
    {
        self::assertSame(
            'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse',
            GeminiProvider::endpointUrl('https://generativelanguage.googleapis.com', 'gemini-2.5-flash'),
        );
        self::assertSame(
            'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent',
            GeminiProvider::endpointUrl('https://generativelanguage.googleapis.com/v1beta/', 'models/gemini-2.5-pro', false),
        );
        self::assertSame(
            'https://proxy.example.com/custom/v1/models/gemini-3-pro:streamGenerateContent?alt=sse',
            GeminiProvider::endpointUrl('https://proxy.example.com/custom/v1', 'gemini-3-pro'),
        );
        self::assertSame(
            'https://proxy.example.com/gemini/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse',
            GeminiProvider::endpointUrl('https://proxy.example.com/gemini/', 'gemini-2.5-flash'),
        );

        $this->expectException(\InvalidArgumentException::class);
        GeminiProvider::endpointUrl('https://generativelanguage.googleapis.com', 'gemini/invalid');
    }

    public function test_auth_header_cannot_be_overridden_by_custom_headers(): void
    {
        $provider = new GeminiProvider(
            apiKey: 'real-gemini-key',
            model: 'gemini-2.5-flash',
            headers: [
                'x-goog-api-key' => 'evil-override',
                'X-Goog-Api-Key' => 'another-override',
                'X-Custom-Header' => 'kept',
            ],
        );

        $headers = $provider->buildRequestHeaders();
        self::assertSame('real-gemini-key', $headers['x-goog-api-key']);
        self::assertSame('kept', $headers['X-Custom-Header']);
        self::assertArrayNotHasKey('X-Goog-Api-Key', $headers);

        $merged = RequestHeaders::mergeCustom(['x-goog-api-key' => 'real'], ['X-GOOG-API-KEY' => 'spoof']);
        self::assertSame(['x-goog-api-key' => 'real'], $merged);
    }

    public function test_thinking_config_distinguishes_gemini_25_gemini_3_and_disabled(): void
    {
        $disabled = new GeminiProvider(apiKey: 'test', model: 'gemini-2.5-pro', thinkingEnabled: false);
        $disabledPayload = $disabled->buildPayload([], [['role' => 'user', 'content' => 'hi']], []);
        self::assertArrayNotHasKey('thinkingConfig', $disabledPayload['generationConfig']);

        $v25 = new GeminiProvider(apiKey: 'test', model: 'gemini-2.5-flash', thinkingEnabled: true, thinkingBudget: 8192);
        $v25Payload = $v25->buildPayload([], [['role' => 'user', 'content' => 'hi']], []);
        self::assertSame(
            ['includeThoughts' => true, 'thinkingBudget' => 8192],
            $v25Payload['generationConfig']['thinkingConfig'],
        );

        $v3 = new GeminiProvider(apiKey: 'test', model: 'gemini-3-pro', thinkingEnabled: true, thinkingBudget: 20000);
        $v3Payload = $v3->buildPayload([], [['role' => 'user', 'content' => 'hi']], []);
        self::assertSame(
            ['includeThoughts' => true, 'thinkingLevel' => 'HIGH'],
            $v3Payload['generationConfig']['thinkingConfig'],
        );

        $v3Medium = new GeminiProvider(apiKey: 'test', model: 'gemini-3.5-flash', thinkingEnabled: true, thinkingBudget: 4000);
        $v3MediumPayload = $v3Medium->buildPayload([], [['role' => 'user', 'content' => 'hi']], []);
        self::assertSame(
            ['includeThoughts' => true, 'thinkingLevel' => 'MEDIUM'],
            $v3MediumPayload['generationConfig']['thinkingConfig'],
        );
    }

    public function test_thought_signature_round_trips_and_is_stripped_for_anthropic(): void
    {
        $gemini = new GeminiProvider(apiKey: 'test', model: 'gemini-3-flash');
        $messages = [
            ['role' => 'user', 'content' => 'Check the weather'],
            [
                'role' => 'assistant',
                'content' => [
                    ['type' => 'thinking', 'thinking' => 'Need tool', 'thought_signature' => 'sig-think'],
                    ['type' => 'thinking', 'thinking' => 'Unsigned Anthropic thought', 'signature' => 'ant-sig'],
                    ['type' => 'text', 'text' => 'Calling tool', 'thought_signature' => 'sig-text'],
                    ['type' => 'tool_use', 'id' => 'call_1', 'name' => 'weather', 'input' => [], 'thought_signature' => 'sig-call'],
                ],
            ],
            [
                'role' => 'user',
                'content' => [
                    ['type' => 'tool_result', 'tool_use_id' => 'call_1', 'content' => 'Sunny', 'is_error' => false],
                ],
            ],
        ];
        $tools = [[
            'name' => 'weather',
            'description' => 'Get weather',
            'input_schema' => ['type' => 'object', 'properties' => []],
        ]];

        $payload = $gemini->buildPayload([['type' => 'text', 'text' => 'Be concise.']], $messages, $tools);
        $encoded = json_encode($payload, JSON_THROW_ON_ERROR);
        self::assertStringContainsString('"args":{}', $encoded);
        self::assertStringContainsString('"properties":{}', $encoded);
        self::assertSame([['parts' => [['text' => 'Be concise.']]]], [$payload['systemInstruction']]);
        self::assertSame([
            ['text' => 'Need tool', 'thought' => true, 'thoughtSignature' => 'sig-think'],
            ['text' => 'Calling tool', 'thoughtSignature' => 'sig-text'],
            ['functionCall' => ['name' => 'weather', 'args' => new \stdClass(), 'id' => 'call_1'], 'thoughtSignature' => 'sig-call'],
        ][0], $payload['contents'][1]['parts'][0]);
        self::assertCount(3, $payload['contents'][1]['parts']);
        self::assertSame('sig-text', $payload['contents'][1]['parts'][1]['thoughtSignature']);
        self::assertSame('sig-call', $payload['contents'][1]['parts'][2]['thoughtSignature']);
        self::assertSame([
            'name' => 'weather',
            'response' => ['result' => 'Sunny'],
            'id' => 'call_1',
        ], $payload['contents'][2]['parts'][0]['functionResponse']);

        $captured = null;
        $anthropic = new AnthropicProvider(
            apiKey: 'ant-key',
            model: 'claude-sonnet-4-6',
            httpClient: new MockHttpClient(static function (string $m, string $u, array $opts) use (&$captured): MockResponse {
                $captured = json_decode((string) $opts['body'], true, 512, JSON_THROW_ON_ERROR);

                return new MockResponse(["event: message_stop\ndata: {}\n\n"]);
            }),
        );
        iterator_to_array($anthropic->streamMessages([], $messages, []));
        foreach ($captured['messages'][1]['content'] as $block) {
            self::assertArrayNotHasKey('thought_signature', $block);
        }
    }

    public function test_multimodal_user_images_and_tool_results_respect_model_generation(): void
    {
        $messages = [
            [
                'role' => 'user',
                'content' => [
                    ['type' => 'text', 'text' => 'Compare'],
                    ['type' => 'image', 'source' => ['type' => 'base64', 'media_type' => 'image/png', 'data' => 'AAAA']],
                    ['type' => 'image', 'source' => ['type' => 'url', 'url' => 'https://example.com/a.jpg', 'media_type' => 'image/jpeg']],
                ],
            ],
            [
                'role' => 'assistant',
                'content' => [['type' => 'tool_use', 'id' => 'c1', 'name' => 'shot', 'input' => []]],
            ],
            [
                'role' => 'user',
                'content' => [[
                    'type' => 'tool_result',
                    'tool_use_id' => 'c1',
                    'content' => [
                        ['type' => 'text', 'text' => 'Captured'],
                        ['type' => 'image', 'source' => ['type' => 'base64', 'media_type' => 'image/png', 'data' => 'BBBB']],
                    ],
                ]],
            ],
        ];

        $v25 = (new GeminiProvider('k', 'gemini-2.5-flash'))->buildPayload([], $messages, []);
        self::assertSame(['inlineData' => ['mimeType' => 'image/png', 'data' => 'AAAA']], $v25['contents'][0]['parts'][1]);
        self::assertSame(['fileData' => ['fileUri' => 'https://example.com/a.jpg', 'mimeType' => 'image/jpeg']], $v25['contents'][0]['parts'][2]);
        self::assertArrayNotHasKey('parts', $v25['contents'][2]['parts'][0]['functionResponse']);
        self::assertStringContainsString('[image attached below]', $v25['contents'][2]['parts'][0]['functionResponse']['response']['result']);
        self::assertSame(['inlineData' => ['mimeType' => 'image/png', 'data' => 'BBBB']], $v25['contents'][2]['parts'][1]);

        $v3 = (new GeminiProvider('k', 'gemini-3-flash'))->buildPayload([], $messages, []);
        self::assertSame(
            [['inlineData' => ['mimeType' => 'image/png', 'data' => 'BBBB']]],
            $v3['contents'][2]['parts'][0]['functionResponse']['parts'],
        );
        self::assertCount(1, $v3['contents'][2]['parts']);
    }

    public function test_usage_metadata_maps_cached_and_thought_tokens(): void
    {
        $sse = implode('', [
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}],\"role\":\"model\"},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":1000,\"cachedContentTokenCount\":800,\"candidatesTokenCount\":30,\"thoughtsTokenCount\":20}}\n\n",
        ]);
        $provider = new GeminiProvider('test', 'gemini-2.5-flash', httpClient: new MockHttpClient([new MockResponse([$sse])]));
        $events = iterator_to_array($provider->streamMessages([], [['role' => 'user', 'content' => 'hi']], []), false);

        $usage = null;
        foreach ($events as $event) {
            if ($event->type === 'message_delta') {
                $usage = $event->data['usage'] ?? null;
            }
        }
        self::assertSame([
            'input_tokens' => 200,
            'output_tokens' => 50,
            'thinking_tokens' => 20,
            'context_input_tokens' => 1000,
            'cache_read_input_tokens' => 800,
        ], $usage);
    }

    public function test_google_rpc_http_errors_including_array_wrapped_streaming_errors(): void
    {
        $cases = [
            [429, json_encode(['error' => ['code' => 429, 'status' => 'RESOURCE_EXHAUSTED', 'message' => 'Quota hit']]), 'rate_limit_error'],
            [503, json_encode(['error' => ['code' => 503, 'status' => 'UNAVAILABLE', 'message' => 'Overloaded']]), 'server_error'],
            [400, json_encode([['error' => ['code' => 400, 'status' => 'INVALID_ARGUMENT', 'message' => 'Bad arg']]]), 'invalid_request_error'],
        ];

        foreach ($cases as [$status, $body, $expectedType]) {
            $provider = new GeminiProvider('test', 'gemini-2.5-flash', httpClient: new MockHttpClient([
                new MockResponse($body, ['http_code' => $status, 'response_headers' => ['retry-after: 0']]),
            ]));
            (new \ReflectionObject($provider))->getProperty('maxRetries')->setValue($provider, 1);

            try {
                iterator_to_array($provider->streamMessages([], [['role' => 'user', 'content' => 'hi']], []));
                self::fail("Expected {$expectedType} for HTTP {$status}");
            } catch (ApiErrorException $e) {
                self::assertSame($expectedType, $e->getErrorType());
                self::assertSame($status, $e->getCode());
            }
        }
    }

    public function test_text_completion_uses_gemini_endpoint_without_root_model_field(): void
    {
        $capturedUrl = null;
        $capturedOptions = null;
        $http = new MockHttpClient(static function (string $m, string $url, array $options) use (&$capturedUrl, &$capturedOptions): MockResponse {
            $capturedUrl = $url;
            $capturedOptions = $options;

            return new MockResponse(json_encode([
                'candidates' => [[
                    'content' => ['parts' => [
                        ['text' => 'hidden thought', 'thought' => true],
                        ['text' => 'Session title'],
                    ]],
                ]],
            ], JSON_THROW_ON_ERROR));
        });
        $settings = new class implements ProviderSettings {
            public function getModel(): string { return 'gemini-2.5-flash'; }
            public function getMaxTokens(): int { return 1024; }
            public function getApiKey(): string { return 'gem-key'; }
            public function getBaseUrl(): string { return GeminiProvider::DEFAULT_BASE_URL; }
            public function isThinkingEnabled(): bool { return false; }
            public function getThinkingBudget(): int { return 0; }
            public function getEffortLevel(): string { return 'auto'; }
            public function isOauthBearer(): bool { return false; }
            public function getHeaders(): array { return ['X-Extra' => '1']; }
        };

        $result = (new TextCompletion($http))->complete('gemini', $settings, 'Write a title', 'Hello', 64);
        self::assertSame('Session title', $result);
        self::assertSame('https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent', $capturedUrl);
        self::assertContains('x-goog-api-key: gem-key', $capturedOptions['headers']);
        self::assertContains('X-Extra: 1', $capturedOptions['headers']);
        $body = json_decode((string) $capturedOptions['body'], true, 512, JSON_THROW_ON_ERROR);
        self::assertArrayNotHasKey('model', $body);
        self::assertSame('Write a title', $body['systemInstruction']['parts'][0]['text']);
        self::assertSame(64, $body['generationConfig']['maxOutputTokens']);
    }

    public function test_capability_registry_and_model_catalog_support_gemini(): void
    {
        $registry = ProviderCapabilityRegistry::defaults();
        $resolved = $registry->resolve(new ResolvedProviderConfig(
            'gemini', null, '', 'gemini-2.5-flash-lite', GeminiProvider::DEFAULT_BASE_URL, 16384, 1048576,
        ));
        self::assertSame(CapabilityStatus::Supported, $resolved->status(ProviderCapabilityRegistry::THINKING));
        self::assertSame(CapabilityStatus::Unsupported, $resolved->status(ProviderCapabilityRegistry::OAUTH_BEARER));
        self::assertSame(1_048_576, ModelCatalog::capabilitiesFor('gemini', 'models/gemini-2.5-flash-lite')?->contextWindow);
        self::assertSame(65_536, ModelCatalog::capabilitiesFor('gemini', 'gemini-2.5-pro')?->maxOutputTokens);
    }
}
