<?php

namespace HaoAi\Provider;

/**
 * Mutable per-turn translator state. Not part of the public API.
 */
final class OpenAiTranslatorState
{
    public bool $messageStartEmitted = false;
    public bool $hasFunctionCall = false;
    /** @var array<int, array{type: string, call_id?: string, text_started?: bool}> */
    public array $contentBlocks = [];
}
