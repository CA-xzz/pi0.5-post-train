"""One Triton launch applies RoPE to Q and K, preserving BF16 multiply rounding."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope(Q, K, C, S, OQ, OK, LENGTH: tl.constexpr, QHEADS: tl.constexpr, KHEADS: tl.constexpr,
          DIM: tl.constexpr, QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr,
          KB: tl.constexpr, KH: tl.constexpr, KS: tl.constexpr, CB: tl.constexpr, CS: tl.constexpr,
          BATCH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    partner = (d + DIM // 2) % DIM
    sign = tl.where(d < DIM // 2, -1., 1.)
    if row < BATCH * QHEADS * LENGTH:
        b = row // (QHEADS * LENGTH)
        h = row // LENGTH % QHEADS
        t = row % LENGTH
        x = tl.load(Q + b*QB + h*QH + t*QS + d, d < DIM, 0).to(tl.float32)
        r = tl.load(Q + b*QB + h*QH + t*QS + partner, d < DIM, 0).to(tl.float32) * sign
        cos = tl.load(C + b*CB + t*CS + d, d < DIM, 0).to(tl.float32)
        sin = tl.load(S + b*CB + t*CS + d, d < DIM, 0).to(tl.float32)
        a = (x*cos).to(Q.dtype.element_ty).to(tl.float32)
        v = (r*sin).to(Q.dtype.element_ty).to(tl.float32)
        tl.store(OQ + row*DIM + d, a+v, d < DIM)
    else:
        row -= BATCH * QHEADS * LENGTH
        b = row // (KHEADS * LENGTH)
        h = row // LENGTH % KHEADS
        t = row % LENGTH
        x = tl.load(K + b*KB + h*KH + t*KS + d, d < DIM, 0).to(tl.float32)
        r = tl.load(K + b*KB + h*KH + t*KS + partner, d < DIM, 0).to(tl.float32) * sign
        cos = tl.load(C + b*CB + t*CS + d, d < DIM, 0).to(tl.float32)
        sin = tl.load(S + b*CB + t*CS + d, d < DIM, 0).to(tl.float32)
        a = (x*cos).to(K.dtype.element_ty).to(tl.float32)
        v = (r*sin).to(K.dtype.element_ty).to(tl.float32)
        tl.store(OK + row*DIM + d, a+v, d < DIM)


def apply_rope(q, k, cos, sin):
    if q.requires_grad or k.requires_grad:
        raise ValueError("RoPE fusion is inference-only")
    oq, ok = torch.empty_like(q, memory_format=torch.contiguous_format), torch.empty_like(k, memory_format=torch.contiguous_format)
    b, qh, length, dim = q.shape
    kh = k.shape[1]
    _rope[(b*(qh+kh)*length,)](q, k, cos, sin, oq, ok, length, qh, kh, dim,
                              *q.stride()[:3], *k.stride()[:3], *cos.stride()[:2], b,
                              triton.next_power_of_2(dim), enable_fp_fusion=False)
    return oq, ok
