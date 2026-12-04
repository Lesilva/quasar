"""Self-contained SM120/SM90 Triton PDL (Programmatic Dependent Launch) helpers for Quasar."""
from __future__ import annotations

import os

import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
    _HAS_GDC = True
except Exception:
    _HAS_GDC = False


def _pdl_enabled() -> bool:
    if not _HAS_GDC:
        return False
    return os.environ.get("SGLANG_TRITON_PDL", os.environ.get("QUASAR_TRITON_PDL", "0")).lower() in (
        "1", "true", "yes", "on",
    )


PDL: bool = _pdl_enabled()


if _HAS_GDC:

    @triton.jit
    def pdl_wait(USE_PDL: tl.constexpr = True):
        if USE_PDL:
            gdc_wait()

    @triton.jit
    def pdl_trigger(USE_PDL: tl.constexpr = True):
        if USE_PDL:
            gdc_launch_dependents()

else:

    @triton.jit
    def pdl_wait(USE_PDL: tl.constexpr = True):
        pass

    @triton.jit
    def pdl_trigger(USE_PDL: tl.constexpr = True):
        pass
