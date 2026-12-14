<?php

declare(strict_types=1);

namespace HaoAi;

final class ModelResponse
{
    /**
     * @param list<ToolCall> $toolCalls
     * @param array{role:string,content:array} $message Complete assistant message for the next request.
     */
    public function __construct(
        public readonly string $text,
        public readonly string $thinking,
        public readonly array $toolCalls,
        public readonly string $finishReason,
        public readonly Usage $usage,
        public readonly ?float $estimatedCost,
        public readonly string $model,
        public readonly array $message,
        public readonly ?string $id = null,
        public readonly bool $usageReported = true,
    ) {}
}
