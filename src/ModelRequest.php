<?php

declare(strict_types=1);

namespace HaoAi;

final class ModelRequest
{
    /**
     * @param list<array{role:string,content:string|array}> $messages
     * @param list<array{name:string,description:string,input_schema:array}> $tools
     */
    public function __construct(
        public readonly array $messages,
        public readonly string|array $systemPrompt = '',
        public readonly array $tools = [],
    ) {
        if ($messages === []) {
            throw new \InvalidArgumentException('At least one message is required.');
        }
    }

    public function systemBlocks(): array
    {
        if (is_array($this->systemPrompt)) {
            return $this->systemPrompt;
        }

        return $this->systemPrompt === '' ? [] : [['type' => 'text', 'text' => $this->systemPrompt]];
    }
}
