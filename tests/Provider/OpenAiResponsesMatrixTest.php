<?php

declare(strict_types=1);

namespace HaoAi\Tests\Provider;

use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\OpenAiProvider;
use Symfony\Component\HttpClient\MockHttpClient;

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
}
