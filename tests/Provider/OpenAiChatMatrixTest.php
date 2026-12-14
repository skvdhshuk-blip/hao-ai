<?php

declare(strict_types=1);

namespace HaoAi\Tests\Provider;

use HaoAi\Provider\LlmProvider;
use HaoAi\Provider\OpenAiChatProvider;
use Symfony\Component\HttpClient\MockHttpClient;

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
}
