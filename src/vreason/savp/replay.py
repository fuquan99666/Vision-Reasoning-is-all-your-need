"""One-shot E3 scheduling. No generation history or gold labels required."""
from dataclasses import dataclass

FIXED_TOKENS = 32


@dataclass
class FixedReplay:
    crop_tokens: int
    signal_step: int | None = None
    request_step: int | None = None
    inserted_step: int | None = None
    skip_reason: str | None = None

    def after_commit(self, step: int, *, thinking: bool, remaining_context: int,
                     remaining_generation: int) -> bool:
        """Call after each LM update, counting generated tokens only (step starts at 0).

        A True result requests a new chunk before sampling the next token.
        The caller must confirm insertion only after a successful forward.
        """
        if self.skip_reason or self.signal_step is not None:
            return False
        if not thinking:
            self.skip_reason = 'think_ended'
            return False
        if step + 1 < FIXED_TOKENS:
            return False
        if step + 1 != FIXED_TOKENS:
            raise ValueError('Missed fixed replay boundary')
        self.signal_step = step
        if not self.crop_tokens:
            self.skip_reason = 'no_crop'
            return False
        self.request_step = step
        if remaining_generation < 1:
            self.skip_reason = 'generation_limit'
        elif remaining_context < self.crop_tokens + 2 + remaining_generation:
            # Reserve both vision delimiters and the unchanged decoding budget.
            self.skip_reason = 'context_limit'
        return self.skip_reason is None

    def confirm(self, step: int, kv_delta: int) -> None:
        if self.request_step != step or self.skip_reason or self.inserted_step is not None:
            raise ValueError('Unexpected replay')
        if kv_delta != self.crop_tokens + 2:
            raise ValueError('Replay KV length mismatch')
        self.inserted_step = step
