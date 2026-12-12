"""One-shot visual replay scheduling. No generation history or gold labels required."""
import re
from dataclasses import dataclass

FIXED_TOKENS = 32
LOOK_AGAIN = re.compile(
    r"\b(?:look(?:ing)? at|check(?:ing)?|examine|inspect)\s+(?:the |this )?"
    r"(?:(?:first|second|original) )?(?:image|picture|photo)\s+again\b", re.I,
)


class ReflectionSignal:
    """Match the plan's strict English phrases on a rolling decoded suffix."""

    def __init__(self):
        self.tail = ""

    def feed(self, piece: str) -> bool:
        self.tail = (self.tail + piece)[-256:]
        return LOOK_AGAIN.search(self.tail) is not None


@dataclass
class ReplaySchedule:
    crop_tokens: int
    entropy_threshold: float | None = None
    reflection: bool = False
    global_tokens: int = 0
    global_only: bool = False

    signal_step: int | None = None
    request_step: int | None = None
    inserted_step: int | None = None
    skip_reason: str | None = None

    @property
    def visual_tokens(self):
        return self.global_tokens + (0 if self.global_only else self.crop_tokens)

    @property
    def delimiters(self):
        return 4 if self.global_tokens and not self.global_only else 2

    def after_commit(self, step: int, *, thinking: bool, remaining_context: int,
                     remaining_generation: int, next_z: float | None = None,
                     look_again: bool = False) -> bool:
        """Call after each LM update, counting generated tokens only (step starts at 0).

        A True result requests a new chunk before sampling the next token.
        The caller must confirm insertion only after a successful forward.
        """
        if self.skip_reason or self.signal_step is not None:
            return False
        if not thinking:
            self.skip_reason = 'think_ended'
            return False
        if self.reflection:
            if not look_again:
                return False
        elif self.entropy_threshold is not None:
            if next_z is None or next_z <= self.entropy_threshold:
                return False
        elif step + 1 < FIXED_TOKENS:
            return False
        elif step + 1 != FIXED_TOKENS:
            raise ValueError('Missed fixed replay boundary')
        self.signal_step = step
        if not self.crop_tokens:
            self.skip_reason = 'no_crop'
            return False
        self.request_step = step
        if remaining_generation < 1:
            self.skip_reason = 'generation_limit'
        elif remaining_context < self.visual_tokens + self.delimiters + remaining_generation:
            # Reserve all vision delimiters and the unchanged decoding budget.
            self.skip_reason = 'context_limit'
        return self.skip_reason is None

    def confirm(self, step: int, kv_delta: int) -> None:
        if self.request_step != step or self.skip_reason or self.inserted_step is not None:
            raise ValueError('Unexpected replay')
        if kv_delta != self.visual_tokens + self.delimiters:
            raise ValueError('Replay KV length mismatch')
        self.inserted_step = step


# Original E3 API.
FixedReplay = ReplaySchedule
