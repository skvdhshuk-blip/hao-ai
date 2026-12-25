<?php

declare(strict_types=1);

namespace HaoAi\Provider;

use HaoAi\Model\DeepSeek;
use HaoAi\Model\ProviderType;
use Symfony\Component\HttpClient\HttpClient;
use Symfony\Contracts\HttpClient\HttpClientInterface;

/** A single REST response for hosts that only need a short piece of plain text. */
final class TextCompletion
{
    public function __construct(
        private readonly ?HttpClientInterface $httpClient = null,
        private readonly int $timeoutSeconds = 15,
    ) {}

    public function complete(
        string $provider,
        ProviderSettings $settings,
        string $systemPrompt,
        string $userPrompt,
        int $maxOutputTokens,
        string $modelOverride = '',
    ): ?string {
        $type = ProviderType::normalizeRequired($provider);
        $key = $settings->getApiKey();
        $model = $modelOverride !== '' ? $modelOverride : $settings->getModel();
        $user = ['role' => 'user', 'content' => $userPrompt];
        $headers = ['content-type' => 'application/json'];
        if ($type === ProviderType::ANTHROPIC) {
            $headers['anthropic-version'] = '2023-06-01';
            if ($settings->isOauthBearer()) {
                $headers['authorization'] = 'Bearer '.$key;
                $headers['anthropic-beta'] = 'oauth-2025-04-20';
            } else {
                $headers['x-api-key'] = $key;
            }
        } elseif ($type === ProviderType::GEMINI) {
            $headers['x-goog-api-key'] = $key;
        } else {
            $headers['authorization'] = 'Bearer '.$key;
        }
        $http = $this->httpClient ?? HttpClient::create(['timeout' => $this->timeoutSeconds]);
        if ($type === ProviderType::GEMINI) {
            $payload = [
                'contents' => [['role' => 'user', 'parts' => [['text' => $userPrompt]]]],
                'generationConfig' => ['maxOutputTokens' => $maxOutputTokens],
            ];
            if ($systemPrompt !== '') {
                $payload['systemInstruction'] = ['parts' => [['text' => $systemPrompt]]];
            }
            $body = $http->request('POST', GeminiProvider::endpointUrl($settings->getBaseUrl(), $model, false), [
                'headers' => RequestHeaders::mergeCustom($headers, RequestHeaders::sanitize($settings->getHeaders())),
                'json' => $payload,
            ])->toArray();
            $chunks = [];
            foreach ($body['candidates'][0]['content']['parts'] ?? [] as $part) {
                if (is_array($part) && empty($part['thought']) && is_string($part['text'] ?? null)) {
                    $chunks[] = $part['text'];
                }
            }

            return $this->text(implode('', $chunks));
        }
        [$path, $payload] = match ($type) {
            ProviderType::OPENAI => ['/v1/responses', [
                'instructions' => $systemPrompt,
                'input' => [[
                    'type' => 'message',
                    'role' => 'user',
                    'content' => [['type' => 'input_text', 'text' => $userPrompt]],
                ]],
                'max_output_tokens' => $maxOutputTokens,
                'store' => false,
            ]],
            ProviderType::OPENAI_CHAT => ['/v1/chat/completions', [
                'max_tokens' => $maxOutputTokens,
                'messages' => [['role' => 'system', 'content' => $systemPrompt], $user],
            ]],
            ProviderType::ANTHROPIC => ['/v1/messages', [
                'max_tokens' => $maxOutputTokens,
                'system' => $systemPrompt,
                'messages' => [$user],
            ]],
        };
        // Small summaries and titles reserve their output budget for visible text.
        if ($type === ProviderType::OPENAI_CHAT && DeepSeek::isOfficial($settings->getBaseUrl())) {
            $payload['thinking'] = ['type' => 'disabled'];
        }
        $body = $http->request('POST', rtrim($settings->getBaseUrl(), '/').$path, [
            'headers' => RequestHeaders::mergeCustom($headers, RequestHeaders::sanitize($settings->getHeaders())),
            'json' => ['model' => $model] + $payload,
        ])->toArray();

        if ($type === ProviderType::OPENAI_CHAT) {
            return $this->text($body['choices'][0]['message']['content'] ?? null);
        }
        if ($type === ProviderType::ANTHROPIC) {
            return $this->firstText($body['content'] ?? [], 'text');
        }
        if (($text = $this->text($body['output_text'] ?? null)) !== null) {
            return $text;
        }
        foreach ($body['output'] ?? [] as $item) {
            if (($item['type'] ?? '') === 'message'
                && ($text = $this->firstText($item['content'] ?? [], 'output_text')) !== null) {
                return $text;
            }
        }

        return null;
    }

    private function firstText(array $blocks, string $type): ?string
    {
        foreach ($blocks as $block) {
            if (($block['type'] ?? null) === $type && ($text = $this->text($block['text'] ?? null)) !== null) {
                return $text;
            }
        }

        return null;
    }

    private function text(mixed $text): ?string
    {
        return is_string($text) && trim($text) !== '' ? trim($text) : null;
    }
}
