<?php

declare(strict_types=1);

use HaoAi\Client;

require is_file(dirname(__DIR__).'/vendor/autoload.php')
    ? dirname(__DIR__).'/vendor/autoload.php'
    : dirname(__DIR__, 3).'/autoload.php';

$provider = getenv('HAO_AI_PROVIDER') ?: 'openai';
$model = getenv('HAO_AI_MODEL');
$keyName = $provider === 'anthropic' ? 'ANTHROPIC_API_KEY' : 'OPENAI_API_KEY';
$key = getenv($keyName);
if (! $key || ! $model) {
    fwrite(STDERR, "Set HAO_AI_MODEL and {$keyName} to run this live example.\n");
    exit(1);
}

$client = new Client(
    provider: $provider, model: $model, apiKey: $key,
    baseUrl: getenv('HAO_AI_BASE_URL') ?: null,
    maxTokens: 512,
);
foreach ($client->stream($argv[1] ?? 'Explain a MySQL index in one sentence.') as $event) {
    if ($event->type === 'text_delta') {
        echo $event->text;
    }
}
echo PHP_EOL;
