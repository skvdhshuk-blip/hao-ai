<?php

declare(strict_types=1);

namespace HaoAi;

/** @see Client::stream() */
final class ModelEvent
{
    public function __construct(
        public readonly string $type,
        public readonly string $text = '',
        public readonly ?ToolCall $toolCall = null,
        public readonly ?Usage $usage = null,
        public readonly ?ModelResponse $response = null,
        public readonly ?int $blockIndex = null,
    ) {}
}
