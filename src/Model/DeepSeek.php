<?php

declare(strict_types=1);

namespace HaoAi\Model;

/** Official DeepSeek Chat Completions endpoint and model IDs. */
final class DeepSeek
{
    public const BASE_URL = 'https://api.deepseek.com';
    public const FLASH = 'deepseek-flash';
    public const PRO = 'deepseek-v4-pro';

    public static function isOfficial(?string $url): bool
    {
        return in_array(rtrim((string) $url, '/'), [self::BASE_URL, self::BASE_URL.'/v1'], true);
    }

    public static function endpoint(?string $url): string
    {
        if ($url !== null && ! self::isOfficial($url)) {
            throw new \InvalidArgumentException('For a custom endpoint use openai_chat with its own API key.');
        }

        return self::BASE_URL;
    }

    public static function isV4(string $model): bool
    {
        return in_array(strtolower(trim($model)), [
            self::FLASH, self::PRO, 'deepseek-v4-flash', 'deepseek-v4-flash-vision-exp',
        ], true);
    }
}
