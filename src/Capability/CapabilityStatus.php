<?php

declare(strict_types=1);

namespace HaoAi\Capability;

/** @internal */
enum CapabilityStatus: string
{
    case Supported = 'supported';
    case Unsupported = 'unsupported';
    case Unknown = 'unknown';
}
