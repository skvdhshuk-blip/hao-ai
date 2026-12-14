<?php

declare(strict_types=1);

namespace HaoAi;

use HaoAi\Model\ModelCatalog;

/** A single response. Cached input and billable input are counted separately. */
final class Usage
{
    public readonly int $contextInputTokens;

    public function __construct(
        public readonly int $inputTokens,
        public readonly int $outputTokens,
        public readonly int $cacheWriteTokens = 0,
        public readonly int $cacheReadTokens = 0,
        ?int $contextInputTokens = null,
    ) {
        $this->contextInputTokens = $contextInputTokens ?? $inputTokens;
    }

    public static function fromArray(array $usage): self
    {
        return new self(
            inputTokens: self::count($usage['input_tokens'] ?? null) ?? 0,
            outputTokens: self::count($usage['output_tokens'] ?? null) ?? 0,
            cacheWriteTokens: self::count($usage['cache_creation_input_tokens'] ?? null) ?? 0,
            cacheReadTokens: self::count($usage['cache_read_input_tokens'] ?? null) ?? 0,
            contextInputTokens: self::count($usage['context_input_tokens'] ?? null),
        );
    }

    private static function count(mixed $value): ?int
    {
        if (is_int($value)) {
            return $value >= 0 ? $value : null;
        }
        if (! is_numeric($value)) {
            return null;
        }
        $number = (float) $value;

        return is_finite($number) && $number >= 0 && $number < PHP_INT_MAX ? (int) $number : null;
    }

    /** @return array{input_tokens:int,context_input_tokens:int,output_tokens:int,cache_creation_input_tokens:int,cache_read_input_tokens:int} */
    public function toArray(): array
    {
        return [
            'input_tokens' => $this->inputTokens,
            'context_input_tokens' => $this->contextInputTokens,
            'output_tokens' => $this->outputTokens,
            'cache_creation_input_tokens' => $this->cacheWriteTokens,
            'cache_read_input_tokens' => $this->cacheReadTokens,
        ];
    }

    /** Estimated USD at catalog prices. A missing price is unknown. */
    public function estimatedCost(string $provider, string $model): ?float
    {
        $price = ModelCatalog::pricingFor($provider, $model);
        if ($price === null) {
            return null;
        }

        return (
            $this->inputTokens * $price['input'] +
            $this->outputTokens * $price['output'] +
            $this->cacheWriteTokens * $price['cache_write'] +
            $this->cacheReadTokens * $price['cache_read']
        ) / 1_000_000;
    }
}
