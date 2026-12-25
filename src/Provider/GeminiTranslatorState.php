<?php

declare(strict_types=1);

namespace HaoAi\Provider;

/** Mutable translation state for one Gemini SSE stream. */
final class GeminiTranslatorState
{
    public bool $messageStartEmitted = false;
    public int $nextBlockIndex = 0;
    public ?int $thinkingBlockIndex = null;
    public bool $thinkingBlockStopped = false;
    public ?int $textBlockIndex = null;
    public bool $textBlockStopped = false;
    public bool $hasFunctionCall = false;
    public int $syntheticCallCounter = 0;
    public ?string $pendingFinishReason = null;
    public bool $pendingFinishReasonEmitted = false;
    /** @var array<string, mixed> */
    public array $pendingUsage = [];
}
