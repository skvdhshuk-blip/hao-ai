<?php

namespace HaoAi\Provider;

use JsonException;

class StreamEvent
{
    public function __construct(
        public readonly string $type,
        public readonly ?array $data = null,
    ) {}

    public static function fromSse(string $eventType, string $rawData): self
    {
        return new self($eventType, self::decodeSseData($rawData, 'provider'));
    }

    /**
     * Decode one SSE JSON payload. Escape raw control characters only inside
     * JSON strings; truncation, invalid UTF-8 and structural damage still fail.
     *
     * @return array<string, mixed>
     */
    public static function decodeSseData(string $rawData, string $provider): array
    {
        if (! str_starts_with(ltrim($rawData), '{')) {
            throw new ApiErrorException(
                "Malformed {$provider} SSE JSON payload: expected a JSON object.",
                'protocol_error',
            );
        }

        try {
            $decoded = json_decode($rawData, true, 512, JSON_THROW_ON_ERROR);
        } catch (JsonException $exception) {
            $escaped = $exception->getCode() === JSON_ERROR_CTRL_CHAR
                ? self::escapeControlCharactersInStrings($rawData)
                : null;
            if ($escaped === null) {
                throw self::malformed($provider, $exception);
            }
            try {
                $decoded = json_decode($escaped, true, 512, JSON_THROW_ON_ERROR);
            } catch (JsonException $repairError) {
                throw self::malformed($provider, $repairError);
            }
        }

        if (! is_array($decoded)) {
            throw new ApiErrorException(
                "Malformed {$provider} SSE JSON payload: expected a JSON object.",
                'protocol_error',
            );
        }

        return $decoded;
    }

    private static function malformed(string $provider, JsonException $cause): ApiErrorException
    {
        return new ApiErrorException(
            "Malformed {$provider} SSE JSON payload: {$cause->getMessage()}",
            'protocol_error',
            previous: $cause,
        );
    }

    private static function escapeControlCharactersInStrings(string $json): ?string
    {
        $escaped = '';
        $start = 0;
        $inString = false;
        $changedString = false;
        for ($i = 0, $length = strlen($json); $i < $length; ++$i) {
            $char = $json[$i];
            if ($inString && $char === '\\') {
                ++$i;
            } elseif ($char === '"') {
                // A colon after this string identifies an object key. Never repair keys.
                if ($changedString && ($json[$i + 1 + strspn($json, " \t\r\n", $i + 1)] ?? '') === ':') {
                    return null;
                }
                $changedString = false;
                $inString = ! $inString;
            } elseif ($inString && ord($char) < 0x20) {
                $escaped .= substr($json, $start, $i - $start).sprintf('\\u%04x', ord($char));
                $start = $i + 1;
                $changedString = true;
            }
        }

        return $start === 0 ? null : $escaped.substr($json, $start);
    }

    /**
     * 判断该事件是否已经提交模型可见内容或可能触发工具副作用。
     */
    public function commitsResponseState(): bool
    {
        return ! in_array($this->type, ['message_start', 'ping'], true);
    }
}
