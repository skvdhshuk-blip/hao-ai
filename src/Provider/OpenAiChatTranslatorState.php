<?php

namespace HaoAi\Provider;

/**
 * Mutable per-turn translator state for the Chat Completions stream.
 *
 * Stream events don't carry explicit content-block indices, so we allocate
 * our own Anthropic-style indices as text / reasoning / tool_use fragments
 * appear, and remember enough state to emit matching content_block_stop
 * events at the right time.
 */
final class OpenAiChatTranslatorState
{
    public bool $messageStartEmitted = false;
    public int $nextBlockIndex = 0;
    public ?int $textBlockIndex = null;
    public bool $textBlockStopped = false;
    public ?int $thinkingBlockIndex = null;
    public bool $thinkingBlockStopped = false;
    /** @var array<int, int> stream tool_call index → synthesized content_block index */
    public array $toolCallBlockIndexByStreamIndex = [];
    /** @var array<int, true> */
    public array $toolCallBlocksClosed = [];
    public bool $hasToolCall = false;
    public ?string $pendingFinishReason = null;
    public bool $pendingFinishReasonEmitted = false;
    /** Whether the provider explicitly ended its SSE stream with data: [DONE]. */
    public bool $sawDone = false;
    /** @var array<string, mixed> */
    public array $pendingUsage = [];
}
