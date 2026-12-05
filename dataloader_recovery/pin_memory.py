"""Small pinned-memory lifecycle model.

Real PyTorch pinned memory is allocated in a worker process and becomes
invalid when that process dies.  This class does not allocate CUDA/PyTorch
storage; it models buffer identity, generation ownership, release and
recreation so recovery decisions can be tested without ``torch``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .model import RecoveryPlan, ReplayItem


DEFAULT_PIN_BUFFER_BYTES = 128


@dataclass
class PinnedBuffer:
    buffer_id: str
    worker_id: str
    generation: int
    sample_index: int
    size_bytes: int
    active: bool = True

    def to_dict(self) -> dict:
        return {
            "buffer_id": self.buffer_id,
            "worker_id": self.worker_id,
            "generation": self.generation,
            "sample_index": self.sample_index,
            "size_bytes": self.size_bytes,
            "active": self.active,
        }


@dataclass
class PinRecoveryReport:
    released_buffer_ids: List[str]
    recreated_buffers: List[PinnedBuffer]

    def to_dict(self) -> dict:
        return {
            "released_buffer_ids": list(self.released_buffer_ids),
            "recreated_buffers": [buffer.to_dict() for buffer in self.recreated_buffers],
        }


class PinnedMemoryRegistry:
    """Tracks logical pinned buffers per worker process generation."""

    def __init__(
        self,
        enabled: bool = True,
        default_size_bytes: int = DEFAULT_PIN_BUFFER_BYTES,
    ) -> None:
        self.enabled = enabled
        self.default_size_bytes = default_size_bytes
        self._buffers: Dict[str, PinnedBuffer] = {}
        self._sequence = 0
        self.released_buffer_ids: List[str] = []

    def allocate(
        self,
        worker_id: str,
        generation: int,
        sample_index: int,
        size_bytes: Optional[int] = None,
    ) -> Optional[PinnedBuffer]:
        """Allocate a logical pinned buffer.

        Returns ``None`` when ``pin_memory`` is disabled in the snapshot.
        """
        if not self.enabled:
            return None
        self._sequence += 1
        buffer_id = "pinned-{}-g{}-s{}-{}".format(
            worker_id, generation, sample_index, self._sequence
        )
        buffer = PinnedBuffer(
            buffer_id=buffer_id,
            worker_id=worker_id,
            generation=generation,
            sample_index=sample_index,
            size_bytes=self.default_size_bytes if size_bytes is None else size_bytes,
            active=True,
        )
        self._buffers[buffer_id] = buffer
        return buffer

    def get(self, buffer_id: str) -> Optional[PinnedBuffer]:
        return self._buffers.get(buffer_id)

    def release(self, buffer_id: str) -> bool:
        buffer = self._buffers.get(buffer_id)
        if buffer is None or not buffer.active:
            return False
        buffer.active = False
        self.released_buffer_ids.append(buffer_id)
        return True

    def release_generation(self, worker_id: str, generation: int) -> List[str]:
        """Release every active buffer owned by one dead process generation."""
        released: List[str] = []
        for buffer in self._buffers.values():
            if (
                buffer.active
                and buffer.worker_id == worker_id
                and buffer.generation == generation
            ):
                buffer.active = False
                released.append(buffer.buffer_id)
        self.released_buffer_ids.extend(released)
        return released

    def active_buffers(
        self,
        worker_id: Optional[str] = None,
        generation: Optional[int] = None,
    ) -> List[PinnedBuffer]:
        result: List[PinnedBuffer] = []
        for buffer in self._buffers.values():
            if not buffer.active:
                continue
            if worker_id is not None and buffer.worker_id != worker_id:
                continue
            if generation is not None and buffer.generation != generation:
                continue
            result.append(buffer)
        return result

    def active_bytes(self) -> int:
        return sum(buffer.size_bytes for buffer in self.active_buffers())

    def recover_plan(self, plan: RecoveryPlan) -> PinRecoveryReport:
        """Release stale buffers and allocate replacement replay buffers."""
        released: List[str] = []
        for buffer_id in plan.stale_pin_buffer_ids:
            buffer = self._buffers.get(buffer_id)
            if buffer is None:
                released.append(buffer_id)
            elif buffer.active:
                self.release(buffer_id)
                released.append(buffer_id)
            else:
                released.append(buffer_id)

        recreated: List[PinnedBuffer] = []
        for item in plan.replay_items:
            buffer = self.allocate(
                worker_id=item.worker_id,
                generation=item.new_generation,
                sample_index=item.sample_index,
            )
            if buffer is not None:
                item.replay_pin_buffer_id = buffer.buffer_id
                recreated.append(buffer)

        return PinRecoveryReport(released_buffer_ids=released, recreated_buffers=recreated)

    @staticmethod
    def new_replay_buffer_id(item: ReplayItem) -> Optional[str]:
        return item.replay_pin_buffer_id
