<?php

declare(strict_types=1);

namespace HaoAi\Tests\Provider;

use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\OpenAiProvider;
use Symfony\Component\HttpClient\MockHttpClient;
use Symfony\Component\HttpClient\Response\MockResponse;

class OpenAiResponsesMatrixTest extends ProviderMatrixContract
{
    protected function providerName(): string
    {
        return 'openai-responses';
    }

    protected function createMockProvider(string $sseFixturePath): LlmProvider
    {
        return new OpenAiProvider(
            apiKey: 'test-key',
            model: 'gpt-4o-mini',
            httpClient: self::buildMockClient($sseFixturePath),
        );
    }

    protected function createMockProviderMulti(MockHttpClient $client): LlmProvider
    {
        return new OpenAiProvider(
            apiKey: 'test-key',
            model: 'gpt-4o-mini',
            httpClient: $client,
        );
    }

    public function test_responses_maps_cached_input_tokens_and_tool_result_images(): void
    {
        $captured = null;
        $sse = implode('', [
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.1-sol\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":50,\"input_tokens_details\":{\"cached_tokens\":800},\"output_tokens_details\":{\"reasoning_tokens\":20}}}}\n\n",
        ]);
        $provider = new OpenAiProvider(
            apiKey: 'test-key',
            model: 'gpt-6.1-sol',
            httpClient: new MockHttpClient(static function (string $method, string $url, array $options) use (&$captured, $sse): MockResponse {
                $captured = json_decode((string) ($options['body'] ?? ''), true, 512, JSON_THROW_ON_ERROR);

                return new MockResponse([$sse]);
            }),
        );

        $events = iterator_to_array($provider->streamMessages([], [[
            'role' => 'user',
            'content' => [[
                'type' => 'tool_result',
                'tool_use_id' => 'call_img',
                'content' => [
                    ['type' => 'text', 'text' => 'Screenshot'],
                    ['type' => 'image', 'source' => ['type' => 'base64', 'media_type' => 'image/png', 'data' => 'AAAA']],
                ],
            ]],
        ]], []), false);

        $usage = null;
        foreach ($events as $event) {
            if ($event->type === 'message_delta') {
                $usage = $event->data['usage'] ?? null;
            }
        }
        $this->assertSame([
            'input_tokens' => 200,
            'output_tokens' => 50,
            'thinking_tokens' => 20,
            'context_input_tokens' => 1000,
            'cache_read_input_tokens' => 800,
        ], $usage);

        $this->assertSame('function_call_output', $captured['input'][0]['type']);
        $this->assertSame([
            ['type' => 'input_text', 'text' => 'Screenshot'],
            ['type' => 'input_image', 'image_url' => 'data:image/png;base64,AAAA'],
        ], $captured['input'][0]['output']);
    }

    public function test_capability_registry_recognizes_gpt6_and_minimax_m4(): void
    {
        $registry = \HaoAi\Capability\ProviderCapabilityRegistry::defaults();
        $gpt6 = $registry->resolve(new \HaoAi\Model\ResolvedProviderConfig('openai', null, '', 'gpt-6.3-astra', 'https://api.openai.com', 16384, 128000));
        $minimax = $registry->resolve(new \HaoAi\Model\ResolvedProviderConfig('openai_chat', null, '', 'MiniMax-M4', 'https://api.minimax.cn', 16384, 200000));

        $this->assertSame(\HaoAi\Capability\CapabilityStatus::Supported, $gpt6->status(\HaoAi\Capability\ProviderCapabilityRegistry::THINKING));
        $this->assertSame(\HaoAi\Capability\CapabilityStatus::Supported, $minimax->status(\HaoAi\Capability\ProviderCapabilityRegistry::THINKING));
        $this->assertTrue(\HaoAi\Model\ModelCatalog::capabilitiesFor('openai_chat', 'MiniMax-M4')?->supportsImages);
    }
}
