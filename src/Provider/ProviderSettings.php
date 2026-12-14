<?php

declare(strict_types=1);

namespace HaoAi\Provider;

/** Optional, run-scoped configuration for hosts that switch models between turns. */
interface ProviderSettings
{
    public function getModel(): string;

    public function getMaxTokens(): int;

    public function getApiKey(): string;

    public function getBaseUrl(): string;

    public function isThinkingEnabled(): bool;

    public function getThinkingBudget(): int;

    public function getEffortLevel(): string;

    public function isOauthBearer(): bool;

    /** @return array<string, string> */
    public function getHeaders(): array;
}
