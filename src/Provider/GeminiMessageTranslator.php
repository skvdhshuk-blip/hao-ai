<?php

declare(strict_types=1);

namespace HaoAi\Provider;

/** Translate multimodal history and tool schemas to the Gemini REST API format. */
trait GeminiMessageTranslator
{
    /**
     * @param array<int, array<string, mixed>> $systemPrompt
     */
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

    /**
     * @param array<int, array<string, mixed>> $messages
     * @return array<int, array{role: string, parts: array<int, array<string, mixed>>}>
     */
    private function translateMessages(array $messages, bool $supportsMultimodalFunctionResponse): array
    {
        $contents = [];
        /** @var array<string, string> $toolNamesById */
        $toolNamesById = [];

        foreach ($messages as $message) {
            $role = ($message['role'] ?? 'user') === 'assistant' ? 'model' : 'user';
            $content = $message['content'] ?? '';

            if (is_string($content)) {
                if (trim($content) === '') {
                    continue;
                }
                $this->appendRoleParts($contents, $role, [['text' => $content]]);
                continue;
            }

            if (! is_array($content)) {
                continue;
            }

            $parts = $role === 'model'
                ? $this->translateModelBlocks($content, $toolNamesById)
                : $this->translateUserBlocks($content, $toolNamesById, $supportsMultimodalFunctionResponse);

            if ($parts !== []) {
                $this->appendRoleParts($contents, $role, $parts);
            }
        }

        return $contents;
    }

    /**
     * @param array<int, array{role: string, parts: array<int, array<string, mixed>>}> $contents
     * @param array<int, array<string, mixed>> $parts
     */
    private function appendRoleParts(array &$contents, string $role, array $parts): void
    {
        $lastIndex = count($contents) - 1;
        if ($lastIndex >= 0 && $contents[$lastIndex]['role'] === $role) {
            array_push($contents[$lastIndex]['parts'], ...$parts);

            return;
        }

        $contents[] = ['role' => $role, 'parts' => $parts];
    }

    /**
     * @param array<int, mixed> $content
     * @param array<string, string> $toolNamesById
     * @return array<int, array<string, mixed>>
     */
    private function translateUserBlocks(
        array $content,
        array $toolNamesById,
        bool $supportsMultimodalFunctionResponse,
    ): array {
        $parts = [];
        $trailingImages = [];

        foreach ($content as $block) {
            if (! is_array($block)) {
                continue;
            }
            $type = $block['type'] ?? '';

            if ($type === 'text') {
                $text = (string) ($block['text'] ?? '');
                if ($text !== '') {
                    $parts[] = ['text' => $text];
                }
            } elseif ($type === 'image') {
                $imagePart = $this->translateImageBlock($block);
                if ($imagePart !== null) {
                    $parts[] = $imagePart;
                }
            } elseif ($type === 'tool_result') {
                $toolUseId = (string) ($block['tool_use_id'] ?? '');
                $explicitName = is_string($block['name'] ?? null) && trim($block['name']) !== ''
                    ? trim($block['name'])
                    : null;
                $name = $toolNamesById[$toolUseId] ?? $explicitName ?? 'unknown_tool';
                [$text, $attachedImages] = $this->extractToolResultParts($block['content'] ?? '');

                if ($attachedImages !== [] && ! $supportsMultimodalFunctionResponse) {
                    $text = $text === '' ? '[image attached below]' : $text."\n[image attached below]";
                }

                $responsePayload = ! empty($block['is_error'])
                    ? ['error' => $text]
                    : ['result' => $text];

                $functionResponse = [
                    'name' => $name,
                    'response' => $responsePayload,
                ];
                if ($toolUseId !== '') {
                    $functionResponse['id'] = $toolUseId;
                }
                if ($attachedImages !== []) {
                    if ($supportsMultimodalFunctionResponse) {
                        $functionResponse['parts'] = $attachedImages;
                    } else {
                        array_push($trailingImages, ...$attachedImages);
                    }
                }

                $parts[] = ['functionResponse' => $functionResponse];
            }
        }

        if ($trailingImages !== []) {
            array_push($parts, ...$trailingImages);
        }

        return $parts;
    }

    /**
     * @param array<int, mixed> $content
     * @param array<string, string> $toolNamesById
     * @return array<int, array<string, mixed>>
     */
    private function translateModelBlocks(array $content, array &$toolNamesById): array
    {
        $parts = [];

        foreach ($content as $block) {
            if (! is_array($block)) {
                continue;
            }
            $type = $block['type'] ?? '';
            $sig = is_string($block['thought_signature'] ?? null) && $block['thought_signature'] !== ''
                ? $block['thought_signature']
                : null;

            if ($type === 'thinking') {
                // Only replay thinking blocks carrying a Gemini thought signature;
                // unsigned or Anthropic-signed thinking blocks are dropped.
                if ($sig !== null) {
                    $parts[] = [
                        'text' => (string) ($block['thinking'] ?? ''),
                        'thought' => true,
                        'thoughtSignature' => $sig,
                    ];
                }
            } elseif ($type === 'text') {
                $text = (string) ($block['text'] ?? '');
                if ($text === '' && $sig === null) {
                    continue;
                }
                $part = ['text' => $text];
                if ($sig !== null) {
                    $part['thoughtSignature'] = $sig;
                }
                $parts[] = $part;
            } elseif ($type === 'tool_use') {
                $id = (string) ($block['id'] ?? '');
                $name = (string) ($block['name'] ?? '');
                if ($id !== '' && $name !== '') {
                    $toolNamesById[$id] = $name;
                }

                $functionCall = [
                    'name' => $name,
                    'args' => $this->normalizeFunctionCallArgs($block['input'] ?? null),
                ];
                if ($id !== '') {
                    $functionCall['id'] = $id;
                }

                $part = ['functionCall' => $functionCall];
                if ($sig !== null) {
                    $part['thoughtSignature'] = $sig;
                }
                $parts[] = $part;
            }
        }

        return $parts;
    }

    /**
     * @return array{0: string, 1: array<int, array<string, mixed>>}
     */
    private function extractToolResultParts(mixed $content): array
    {
        if (is_string($content)) {
            return [$content, []];
        }

        if (! is_array($content)) {
            return ['', []];
        }

        $textParts = [];
        $images = [];
        foreach ($content as $block) {
            if (! is_array($block)) {
                continue;
            }
            $type = $block['type'] ?? '';
            if ($type === 'text' && is_string($block['text'] ?? null)) {
                $textParts[] = $block['text'];
            } elseif ($type === 'image') {
                $imagePart = $this->translateImageBlock($block);
                if ($imagePart !== null) {
                    $images[] = $imagePart;
                } else {
                    $textParts[] = '[image omitted]';
                }
            }
        }

        return [implode("\n", $textParts), $images];
    }

    /**
     * @param array<string, mixed> $block
     * @return array<string, mixed>|null
     */
    private function translateImageBlock(array $block): ?array
    {
        $source = $block['source'] ?? null;
        if (! is_array($source)) {
            return null;
        }

        if (($source['type'] ?? '') === 'base64'
            && is_string($source['media_type'] ?? null)
            && is_string($source['data'] ?? null)) {
            return [
                'inlineData' => [
                    'mimeType' => $source['media_type'],
                    'data' => $source['data'],
                ],
            ];
        }

        if (($source['type'] ?? '') === 'url' && is_string($source['url'] ?? null)) {
            $fileData = ['fileUri' => $source['url']];
            if (is_string($source['media_type'] ?? null) && $source['media_type'] !== '') {
                $fileData['mimeType'] = $source['media_type'];
            }

            return ['fileData' => $fileData];
        }

        return null;
    }

    private function normalizeFunctionCallArgs(mixed $input): mixed
    {
        if (is_string($input)) {
            $trimmed = trim($input);
            if ($trimmed === '' || $trimmed === 'null' || $trimmed === '{}') {
                return new \stdClass();
            }
            $decoded = json_decode($trimmed, true);
            if (is_array($decoded)) {
                return ($decoded === [] || array_is_list($decoded)) ? new \stdClass() : $decoded;
            }

            return new \stdClass();
        }

        if ($input instanceof \stdClass) {
            return $input;
        }

        if (is_array($input)) {
            return ($input === [] || array_is_list($input)) ? new \stdClass() : $input;
        }

        return new \stdClass();
    }

    /**
     * @param array<int, array<string, mixed>> $tools
     * @return array<int, array{functionDeclarations: array<int, array<string, mixed>>}>
     */
    private function translateTools(array $tools): array
    {
        $declarations = [];
        foreach ($tools as $tool) {
            $schema = $tool['input_schema'] ?? ['type' => 'object', 'properties' => new \stdClass()];
            if (is_array($schema)) {
                unset($schema['cache_control']);
                if (! isset($schema['type'])) {
                    $schema['type'] = 'object';
                }
                if (! isset($schema['properties'])) {
                    $schema['properties'] = new \stdClass();
                }
                $schema = $this->normalizeSchemaObjects($schema);
            }

            $declarations[] = [
                'name' => (string) ($tool['name'] ?? ''),
                'description' => (string) ($tool['description'] ?? ''),
                'parametersJsonSchema' => $schema,
            ];
        }

        return [['functionDeclarations' => $declarations]];
    }

    /**
     * @param array<mixed> $node
     * @return array<mixed>
     */
    private function normalizeSchemaObjects(array $node): array
    {
        foreach ($node as $key => $value) {
            if ($key === 'properties' && $value === []) {
                $node[$key] = new \stdClass();
            } elseif (is_array($value)) {
                $node[$key] = $this->normalizeSchemaObjects($value);
            }
        }

        return $node;
    }
}
