<?php

declare(strict_types=1);

namespace HaoAi\Tests;

use HaoAi\Client;
use HaoAi\ModelRequest;
use HaoAi\Provider\ApiErrorException;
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
            new MockResponse(["event: message_start\ndata: {\"message\":{}}\n\n"]),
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
