<?php

declare(strict_types=1);

namespace HaoAi\Tests;

use HaoAi\Client;
use HaoAi\ModelRequest;
use HaoAi\Provider\ApiErrorException;
use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\StreamEvent;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;
use Symfony\Component\HttpClient\MockHttpClient;
use Symfony\Component\HttpClient\Response\MockResponse;

final class ClientTest extends TestCase
{
    public static function protocols(): iterable
    {
        yield ['anthropic', 'anthropic'];
        yield ['openai', 'openai-responses'];
        yield ['openai_chat', 'openai-chat'];
    }

    #[DataProvider('protocols')]
    public function test_complete_and_stream_expose_one_response_contract(string $provider, string $fixture): void
    {
        $client = new Client($provider, 'fixture', 'test', httpClient: new MockHttpClient([
            $this->fixture($fixture, 'text-only'),
            $this->fixture($fixture, 'thinking'),
            $this->fixture($fixture, 'tool-call'),
        ]));

        $answer = $client->complete('Say hi');
        self::assertSame('hi', $answer->text);
        self::assertSame('stop', $answer->finishReason);
        self::assertTrue($answer->usageReported);
        self::assertSame(10, $answer->usage->inputTokens);
        self::assertSame(2, $answer->usage->outputTokens);
        self::assertSame($provider === 'anthropic' ? 0.00002 : null, $answer->estimatedCost);

        $stream = $client->stream('Think');
        $events = iterator_to_array($stream);
        self::assertSame(['thinking_delta', 'text_delta', 'usage', 'final'], array_column($events, 'type'));
        self::assertSame('check the contract', $events[0]->text);
        self::assertSame($events[0]->text, $stream->getReturn()->thinking);
        self::assertSame('done', $events[1]->text);
        self::assertSame($events[3]->response, $stream->getReturn());

        $events = iterator_to_array($client->stream(new ModelRequest(
            messages: [['role' => 'user', 'content' => 'What time is it?']],
            tools: [['name' => 'get_time', 'description' => 'Read time', 'input_schema' => ['type' => 'object']]],
        )));
        self::assertSame(['tool_call', 'usage', 'final'], array_column($events, 'type'));
        self::assertSame('tool_calls', $events[2]->response->finishReason);
        self::assertSame('get_time', $events[0]->toolCall->name);
        self::assertSame($events[0]->toolCall->id, $events[2]->response->message['content'][0]['id']);
        self::assertNull($events[0]->toolCall->inputError);
    }

    public function test_tools_stream_as_their_blocks_close_and_the_final_response_keeps_source_order(): void
    {
        $transport = new class implements LlmProvider {
            public bool $finished = false;

            public function streamMessages(
                array $systemPrompt,
                array $messages,
                array $tools,
                ?callable $onRawEvent = null,
                ?callable $shouldAbort = null,
            ): \Generator {
                foreach ([2, 5, 7] as $index) {
                    yield new StreamEvent('content_block_start', [
                        'index' => $index,
                        'content_block' => ['type' => 'tool_use', 'name' => 'read', 'id' => "id-$index", 'input' => ['page' => $index]],
                    ]);
                }
                yield new StreamEvent('content_block_stop', ['index' => 5]);
                yield new StreamEvent('content_block_stop', ['index' => 5]);
                $this->finished = true;
                // A gateway can omit the remaining block stops and the final message_stop.
                yield new StreamEvent('message_delta', ['delta' => ['stop_reason' => 'end_turn']]);
            }

            public function getLastRateLimitHeaders(): array
            {
                return [];
            }
        };
        $stream = (new Client($transport, 'local'))->stream('read');
        $first = $stream->current();
        self::assertFalse($transport->finished);
        self::assertSame('id-5', $first->toolCall->id);
        $events = iterator_to_array($stream);
        self::assertSame(['tool_call', 'tool_call', 'tool_call', 'usage', 'final'], array_column($events, 'type'));
        self::assertSame([5, 2, 7], array_column(array_slice($events, 0, 3), 'blockIndex'));
        $calls = $stream->getReturn()->toolCalls;
        self::assertSame(['id-2', 'id-5', 'id-7'], array_column($calls, 'id'));
        self::assertSame($first->toolCall, $calls[1]);
        self::assertFalse($stream->getReturn()->usageReported);
    }

    public function test_cancellation_after_one_tool_event_drops_remaining_calls_and_the_replay_blocks(): void
    {
        $body = '';
        foreach ([1, 2] as $index) {
            $data = ['index' => $index, 'content_block' => [
                'type' => 'tool_use', 'name' => 'read', 'id' => "id-$index", 'input' => ['page' => $index],
            ]];
            $body .= "event: content_block_start\ndata: ".json_encode($data, JSON_THROW_ON_ERROR)."\n\n";
        }
        $body .= "event: message_stop\ndata: {}\n\n";
        $http = new MockHttpClient([new MockResponse([$body])]);
        $cancelled = false;
        $stream = (new Client('anthropic', 'local', 'test', httpClient: $http))->stream(
            'read', static function () use (&$cancelled): bool { return $cancelled; },
        );
        $events = [];
        foreach ($stream as $event) {
            $events[] = $event->type;
            if ($event->type === 'tool_call') {
                $cancelled = true;
            }
        }
        self::assertSame(['tool_call', 'usage', 'final'], $events);
        self::assertSame('cancelled', $stream->getReturn()->finishReason);
        self::assertSame([], $stream->getReturn()->toolCalls);
        self::assertSame([], $stream->getReturn()->message['content']);
        self::assertSame(1, $http->getRequestsCount());
    }

    public function test_cancel_after_first_fragment_never_emits_a_tool_call_or_retries(): void
    {
        $http = new MockHttpClient([$this->fixture('anthropic', 'thinking')]);
        $client = new Client('anthropic', 'fixture', 'test', httpClient: $http);
        $cancelled = false;
        $stream = $client->stream('Think', static function () use (&$cancelled): bool {
            return $cancelled;
        });
        foreach ($stream as $event) {
            if ($event->type === 'thinking_delta') {
                $cancelled = true;
            }
        }
        self::assertSame('cancelled', $stream->getReturn()->finishReason);
        self::assertSame('', $stream->getReturn()->text);
        self::assertSame([], $stream->getReturn()->toolCalls);
        self::assertSame(1, $http->getRequestsCount());
    }

    public function test_truncated_stream_is_not_a_final_answer(): void
    {
        $client = new Client('anthropic', 'fixture', 'test', httpClient: new MockHttpClient([
            new MockResponse([
                "event: message_start\ndata: {\"message\":{}}\n\n",
                "event: message_delta\ndata: {\"delta\":{},\"usage\":{\"output_tokens\":1}}\n\n",
            ]),
        ]));
        $this->expectException(ApiErrorException::class);
        $client->complete('Say hi');
    }

    public function test_a_retryable_error_after_visible_output_never_replays_the_request(): void
    {
        $http = new MockHttpClient([
            new MockResponse([
                "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"partial\"}}\n\n",
                "event: error\ndata: {\"error\":{\"type\":\"api_error\",\"message\":\"closed\"}}\n\n",
            ], ['response_headers' => ['retry-after: 0']]),
            $this->fixture('anthropic', 'text-only'),
        ]);
        $client = new Client('anthropic', 'fixture', 'test', httpClient: $http);
        $output = '';
        try {
            foreach ($client->stream('Go') as $event) {
                $output .= $event->text;
            }
            self::fail('The provider error should surface.');
        } catch (ApiErrorException $error) {
            self::assertSame('api_error', $error->getErrorType());
        }
        self::assertSame(1, $http->getRequestsCount());
        self::assertSame('partial', $output);
    }

    public function test_malformed_tool_arguments_are_reported_and_signatures_survive_replay(): void
    {
        $frames = [
            ['content_block_start', ['index' => 0, 'content_block' => ['type' => 'thinking', 'thinking' => 'think']]],
            ['content_block_delta', ['index' => 0, 'delta' => ['type' => 'signature_delta', 'signature' => 'one']]],
            ['content_block_delta', ['index' => 0, 'delta' => ['type' => 'signature_delta', 'signature' => 'two']]],
            ['content_block_start', ['index' => 1, 'content_block' => ['type' => 'tool_use', 'id' => 'bad', 'name' => 'lookup']]],
            ['content_block_delta', ['index' => 1, 'delta' => ['type' => 'input_json_delta', 'partial_json' => '[42]']]],
            ['content_block_start', ['index' => 2, 'content_block' => ['type' => 'tool_use', 'id' => 'empty', 'name' => 'list']]],
            ['content_block_delta', ['index' => 2, 'delta' => ['type' => 'input_json_delta', 'partial_json' => '[]']]],
            ['message_delta', ['delta' => ['stop_reason' => 'tool_use']]],
        ];
        $body = '';
        foreach ($frames as [$name, $data]) {
            $body .= "event: {$name}\ndata: ".json_encode($data, JSON_THROW_ON_ERROR)."\n\n";
        }
        $reply = (new Client('anthropic', 'fixture', 'test', httpClient: new MockHttpClient([
            new MockResponse([$body]),
        ])))->complete('Go');
        self::assertSame('onetwo', $reply->message['content'][0]['signature']);
        self::assertSame('[42]', $reply->toolCalls[0]->rawInput);
        self::assertNotNull($reply->toolCalls[0]->inputError);
        self::assertSame([], $reply->toolCalls[1]->input);
        self::assertNull($reply->toolCalls[1]->inputError);
    }

    private function fixture(string $provider, string $name): MockResponse
    {
        return new MockResponse([file_get_contents(__DIR__."/fixtures/provider-matrix/sse/{$provider}-{$name}.sse")]);
    }
}
