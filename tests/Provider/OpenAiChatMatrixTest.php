<?php

declare(strict_types=1);

namespace HaoAi\Tests\Provider;

use HaoAi\Provider\ApiErrorException;
use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\OpenAiChatProvider;
use HaoAi\Provider\StreamEvent;
use Symfony\Component\HttpClient\MockHttpClient;
use Symfony\Component\HttpClient\Response\MockResponse;

class OpenAiChatMatrixTest extends ProviderMatrixContract
{
    protected function providerName(): string
    {
        return 'openai-chat';
    }

    protected function createMockProvider(string $sseFixturePath): LlmProvider
    {
        return new OpenAiChatProvider(
            apiKey: 'test-key',
            model: 'gpt-4o-mini',
            httpClient: self::buildMockClient($sseFixturePath),
        );
    }

    protected function createMockProviderMulti(MockHttpClient $client): LlmProvider
    {
        return new OpenAiChatProvider(
            apiKey: 'test-key',
            model: 'gpt-4o-mini',
            httpClient: $client,
        );
    }

    public function test_stream_joins_split_multiline_event_after_earlier_events(): void
    {
        $first = json_encode(['choices' => [['delta' => ['content' => 'a']]]], JSON_THROW_ON_ERROR);
        $chunks = [
            "data: {$first}\n\ndata: {\"choices\": [\r",
            "\n: heartbeat\r\ndata: {\"delta\": {\"co",
            "ntent\": \"b\"}}\r\ndata: ]}\r\n\r\ndata: [DONE]",
        ];
        $provider = $this->createMockProviderMulti(new MockHttpClient(new MockResponse($chunks)));
        $events = iterator_to_array($provider->streamMessages([], [['role' => 'user', 'content' => 'hi']], []), false);

        $texts = [];
        foreach ($events as $event) {
            if ($event->type === 'content_block_delta' && ($event->data['delta']['type'] ?? '') === 'text_delta') {
                $texts[] = $event->data['delta']['text'];
            }
        }
        $this->assertSame(['a', 'b'], $texts);
    }

    public function test_sse_repairs_control_characters_only_in_json_strings(): void
    {
        $decoded = StreamEvent::decodeSseData('{"delta": {"content": "one' . "\t" . 'two' . "\x01" . '"}}', 'test');

        $this->assertSame("one\ttwo\x01", $decoded['delta']['content']);
    }

    public function test_sse_rejects_malformed_and_non_utf8_data_without_repairing_structure(): void
    {
        foreach (['{"choices": [}', '{"choices":', "{\"choices\": \"\xff\"}", "{\"co\nntent\" :1}", "{\"delta\":\"a\tb\",}", "{\"delta\":\"a\t\xff\"}"] as $body) {
            try {
                StreamEvent::decodeSseData($body, 'test');
                $this->fail('Malformed SSE payload must fail.');
            } catch (ApiErrorException $error) {
                $this->assertSame('protocol_error', $error->getErrorType());
            }
        }
    }

    public function test_multiline_event_limit_counts_inserted_newline(): void
    {
        $line = 'data: '.str_repeat('x', 2 * 1024 * 1024)."\n";
        $client = new MockHttpClient(new MockResponse([$line, $line]));
        $provider = $this->createMockProviderMulti($client);
        try {
            iterator_to_array($provider->streamMessages([], [], []));
            $this->fail('Oversized event accepted.');
        } catch (ApiErrorException $error) {
            $this->assertSame('protocol_error', $error->getErrorType());
            $this->assertStringContainsString('event exceeded', $error->getMessage());
            $this->assertSame(1, $client->getRequestsCount());
        }
    }

    public function test_eof_flushes_last_json_and_done_stops_processing(): void
    {
        $line = 'data: {"choices":[{"delta":{"content":"last"},"finish_reason":"stop"}]}';
        foreach (['', "\n\ndata: [DONE]\n\ndata: invalid\n\n"] as $suffix) {
            $provider = $this->createMockProviderMulti(new MockHttpClient(new MockResponse([$line.$suffix])));
            $events = iterator_to_array($provider->streamMessages([], [], []), false);
            $this->assertSame(['last'], array_column(array_column(array_column($events, 'data'), 'delta'), 'text'));
            $this->assertSame('message_stop', end($events)->type);
        }
    }

    public function test_protocol_error_is_not_retried_after_message_start(): void
    {
        $provider = new OpenAiChatProvider(
            apiKey: 'test-key',
            model: 'gpt-4o-mini',
            httpClient: new MockHttpClient([
                new MockResponse(["data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n", "data: {not-json\n\n"], ['http_code' => 200]),
                new MockResponse(["data: {\"choices\":[{\"delta\":{\"content\":\"duplicate\"}}]}\n\n"], ['http_code' => 200]),
            ]),
        );
        $events = [];

        try {
            foreach ($provider->streamMessages([], [['role' => 'user', 'content' => 'hi']], []) as $event) {
                $events[] = $event;
            }
            $this->fail('Malformed stream should fail.');
        } catch (ApiErrorException $error) {
            $this->assertSame('protocol_error', $error->getErrorType());
        }

        $this->assertNotEmpty($events);
        $this->assertFalse(in_array('duplicate', array_map(
            static fn (StreamEvent $event): string => (string) ($event->data['delta']['text'] ?? ''),
            $events,
        ), true));
    }

    public function test_tool_result_images_are_attached_in_trailing_user_message(): void
    {
        $captured = null;
        $provider = $this->createMockProviderMulti(new MockHttpClient(
            static function (string $method, string $url, array $options) use (&$captured): MockResponse {
                $captured = json_decode((string) ($options['body'] ?? ''), true, 512, JSON_THROW_ON_ERROR);

                return new MockResponse(["data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"]);
            },
        ));
        iterator_to_array($provider->streamMessages([], [[
            'role' => 'user',
            'content' => [[
                'type' => 'tool_result',
                'tool_use_id' => 'call_1',
                'content' => [
                    ['type' => 'text', 'text' => 'Image: /tmp/a.png'],
                    ['type' => 'image', 'source' => ['type' => 'base64', 'media_type' => 'image/png', 'data' => 'iVBORw0KGgo=']],
                ],
            ]],
        ]], []), false);

        $this->assertIsArray($captured);
        $this->assertSame('tool', $captured['messages'][0]['role']);
        $this->assertStringContainsString('[image attached below]', $captured['messages'][0]['content']);
        $this->assertSame('user', $captured['messages'][1]['role']);
        $this->assertSame('image_url', $captured['messages'][1]['content'][1]['type']);
        $this->assertSame('data:image/png;base64,iVBORw0KGgo=', $captured['messages'][1]['content'][1]['image_url']['url']);
    }

    public function test_native_stream_open_failure_includes_redacted_reason_and_retries_before_commit(): void
    {
        $provider = new class(
            apiKey: 'secret-key-xyz',
            model: 'gpt-4o-mini',
            baseUrl: 'https://user:pass@127.0.0.1:1/secret/path?token=secret-key-xyz',
        ) extends OpenAiChatProvider {
            public int $retries = 0;

            protected function getRetryDelay(int $attempt, \Throwable $e): float
            {
                $this->retries++;

                return 0.0;
            }
        };
        (new \ReflectionObject($provider))->getProperty('maxRetries')->setValue($provider, 2);

        try {
            iterator_to_array($provider->streamMessages([], [['role' => 'user', 'content' => 'hi']], []));
            $this->fail('Expected transport error.');
        } catch (ApiErrorException $error) {
            $this->assertSame(1, $provider->retries);
            $this->assertSame('transport_error', $error->getErrorType());
            $this->assertStringContainsString('https://127.0.0.1:1:', $error->getMessage());
            $this->assertStringNotContainsString('secret-key-xyz', $error->getMessage());
            $this->assertStringNotContainsString('user:pass', $error->getMessage());
            $this->assertStringNotContainsString('/secret/path', $error->getMessage());
        }
    }
}
