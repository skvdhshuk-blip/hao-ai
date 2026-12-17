<?php

declare(strict_types=1);

namespace HaoAi\Provider;

/** Translate multimodal history and tool schemas to the Chat Completions request format. */
trait ChatMessageTranslator
{

    private function translateMessages(array $systemPrompt, array $messages, bool $replayReasoning): array
    {
        $out = [];

        $systemText = $this->extractSystemText($systemPrompt);
        if ($systemText !== '') {
            $out[] = ['role' => 'system', 'content' => $systemText];
        }

        foreach ($messages as $message) {
            $role = $message['role'] ?? 'user';
            $content = $message['content'] ?? '';

            if (is_string($content)) {
                if (trim($content) === '') {
                    continue;
                }
                $out[] = ['role' => $role, 'content' => $content];
                continue;
            }

            if (! is_array($content)) {
                continue;
            }

            if ($role === 'user') {
                $this->appendUserBlocks($out, $content);
            } elseif ($role === 'assistant') {
                $this->appendAssistantBlocks($out, $content, $replayReasoning);
            }
        }

        return $out;
    }

    private function appendUserBlocks(array &$out, array $content): void
    {
        $parts = [];
        $trailingToolResults = [];

        foreach ($content as $block) {
            $type = $block['type'] ?? '';

            if ($type === 'text') {
                $text = (string) ($block['text'] ?? '');
                if ($text === '') {
                    continue;
                }
                $parts[] = ['type' => 'text', 'text' => $text];
            } elseif ($type === 'image') {
                $url = $this->imageBlockToDataUri($block);
                if ($url !== null) {
                    $parts[] = ['type' => 'image_url', 'image_url' => ['url' => $url]];
                }
            } elseif ($type === 'tool_result') {
                $rawContent = $block['content'] ?? '';
                $attachedImages = [];
                if (is_array($rawContent)) {
                    foreach ($rawContent as $item) {
                        if (is_array($item) && ($item['type'] ?? '') === 'image') {
                            $url = $this->imageBlockToDataUri($item);
                            if ($url !== null) {
                                $attachedImages[] = ['type' => 'image_url', 'image_url' => ['url' => $url]];
                            }
                        }
                    }
                }
                $trailingToolResults[] = [
                    'role' => 'tool',
                    'tool_call_id' => (string) ($block['tool_use_id'] ?? ''),
                    'content' => $this->stringifyToolResultContent($rawContent),
                ];
                if ($attachedImages !== []) {
                    if ($parts === []) {
                        $parts[] = ['type' => 'text', 'text' => 'Image(s) returned by the preceding tool result:'];
                    }
                    array_push($parts, ...$attachedImages);
                }
            }
        }

        foreach ($trailingToolResults as $toolMessage) {
            $out[] = $toolMessage;
        }

        if ($parts !== []) {
            // Collapse a single text-only block to a plain string — many
            // proxies mishandle the array form for trivial messages.
            if (count($parts) === 1 && $parts[0]['type'] === 'text') {
                $out[] = ['role' => 'user', 'content' => $parts[0]['text']];
            } else {
                $out[] = ['role' => 'user', 'content' => $parts];
            }
        }
    }

    private function appendAssistantBlocks(array &$out, array $content, bool $replayReasoning): void
    {
        $textParts = [];
        $reasoningParts = [];
        $toolCalls = [];

        foreach ($content as $block) {
            $type = $block['type'] ?? '';
            if ($type === 'text') {
                $text = (string) ($block['text'] ?? '');
                if ($text !== '') {
                    $textParts[] = $text;
                }
            } elseif ($type === 'thinking' && $this->isDeepSeekModel()) {
                $thinking = (string) ($block['thinking'] ?? '');
                if ($thinking !== '') {
                    $reasoningParts[] = $thinking;
                }
            } elseif ($type === 'tool_use') {
                $rawInput = $block['input'] ?? new \stdClass();
                $arguments = is_string($rawInput) ? $rawInput : json_encode($rawInput, JSON_UNESCAPED_UNICODE);
                if ($arguments === false || $arguments === '' || $arguments === 'null') {
                    $arguments = '{}';
                }
                $toolCalls[] = [
                    'id' => (string) ($block['id'] ?? ''),
                    'type' => 'function',
                    'function' => [
                        'name' => (string) ($block['name'] ?? ''),
                        'arguments' => $arguments,
                    ],
                ];
            }
            // Anthropic thinking blocks remain excluded because their replay
            // requires encrypted signatures. DeepSeek explicitly requires its
            // plain reasoning_content to be echoed during tool-call turns.
        }

        if ($textParts === [] && $toolCalls === []) {
            return;
        }

        $message = ['role' => 'assistant'];
        if ($textParts !== []) {
            $message['content'] = implode("\n", $textParts);
        } else {
            $message['content'] = null;
        }
        if ($toolCalls !== []) {
            $message['tool_calls'] = $toolCalls;
        }
        // With tools, DeepSeek also needs previous replies that did not call a tool.
        if ($reasoningParts !== [] && ($toolCalls !== [] || $replayReasoning)) {
            $message['reasoning_content'] = implode('', $reasoningParts);
        }

        $out[] = $message;
    }

    private function translateTools(array $tools): array
    {
        $translated = [];
        foreach ($tools as $tool) {
            $schema = $tool['input_schema'] ?? ['type' => 'object', 'properties' => new \stdClass()];
            if (is_array($schema) && ! isset($schema['properties'])) {
                $schema['properties'] = new \stdClass();
            }
            $translated[] = [
                'type' => 'function',
                'function' => [
                    'name' => (string) ($tool['name'] ?? ''),
                    'description' => (string) ($tool['description'] ?? ''),
                    'parameters' => $schema,
                ],
            ];
        }

        return $translated;
    }

    private function extractSystemText(array $systemPrompt): string
    {
        $parts = [];
        foreach ($systemPrompt as $block) {
            if (is_array($block) && ($block['type'] ?? 'text') === 'text') {
                $text = (string) ($block['text'] ?? '');
                if ($text !== '') {
                    $parts[] = $text;
                }
            }
        }

        return implode("\n\n", $parts);
    }

    private function stringifyToolResultContent(mixed $content): string
    {
        if (is_string($content)) {
            return $content;
        }

        if (! is_array($content)) {
            return '';
        }

        $parts = [];
        foreach ($content as $block) {
            if (! is_array($block)) {
                continue;
            }
            if (($block['type'] ?? '') === 'text' && is_string($block['text'] ?? null)) {
                $parts[] = $block['text'];
            } elseif (($block['type'] ?? '') === 'image') {
                $parts[] = $this->imageBlockToDataUri($block) !== null ? '[image attached below]' : '[image omitted]';
            }
        }

        return implode("\n", $parts);
    }

    private function imageBlockToDataUri(array $block): ?string
    {
        $source = $block['source'] ?? [];
        if (! is_array($source)) {
            return null;
        }
        if (($source['type'] ?? '') === 'url' && is_string($source['url'] ?? null)) {
            return $source['url'];
        }
        if (($source['type'] ?? '') === 'base64'
            && is_string($source['media_type'] ?? null)
            && is_string($source['data'] ?? null)) {
            return 'data:' . $source['media_type'] . ';base64,' . $source['data'];
        }

        return null;
    }

    private function isDeepSeekModel(): bool
    {
        return str_starts_with(strtolower($this->resolveModel()), 'deepseek-');
    }
}
