<?php

declare(strict_types=1);

use HaoAi\Client;
use Symfony\Component\HttpClient\MockHttpClient;
use Symfony\Component\HttpClient\Response\MockResponse;

require is_file(dirname(__DIR__).'/vendor/autoload.php')
    ? dirname(__DIR__).'/vendor/autoload.php'
    : dirname(__DIR__, 3).'/autoload.php';

// Offline. The HTTP client serves a short Chat Completions stream from memory.
$http = new MockHttpClient([new MockResponse([
    'data: {"id":"example","model":"local","choices":[{"delta":{"content":"Order 42 "}}]}'."\n\n",
    'data: {"choices":[{"delta":{"content":"has shipped."},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5}}'."\n\n",
    "data: [DONE]\n\n",
])]);

$client = new Client(provider: 'openai_chat', model: 'local', apiKey: 'offline', httpClient: $http);
$stream = $client->stream('Where is order 42?');
foreach ($stream as $event) {
    if ($event->type === 'text_delta') {
        echo $event->text;
    }
}
$reply = $stream->getReturn();
echo PHP_EOL, $reply->usage->outputTokens, ' output tokens', PHP_EOL;
