# NPU Weight-Residency Decode Bypass Bug

> **Note (2026-06-24):** The residual per-submit decode cost discussed here is the NPU submission round-trip, which is real. But a *much larger* co-resident-process decode stall has since been isolated as **CPU big-core scheduling contention** (an idle co-resident server's threads on the big cores preempting ork-driver's pinned submit thread), NOT an NPU single-stream limit. Rule out core affinity before attributing slow decode to the NPU — see [CPU Big-Core Contention](https://github.com/oRKLLM/ork-driver/wiki/CPU-Big-Core-Contention).

## Executive Summary

During multi-turn conversational chat, a catastrophic performance degradation was observed on Turn 2 and subsequent turns, where token-generation (decode) speeds plummeted to **$\approx 0.5\text{--}1$ tok/s** (extremely slow). However, Turn 1 (the initial prefill and single-token decode) executed at high performance ($15+$ tok/s). 

This document details the root cause of this performance discrepancy and the architectural fix implemented in the `ggml-ork` backend to restore optimal throughput.

---

## Root Cause Analysis

### The Weight-Residency Mechanism
To optimize tensor operations, the `ork-driver` backend implements a weight caching system (`wcache`). Weights are loaded, packed, and marked as resident in the NPU's memory:
* **Turn 1 (Cold Weights)**: On the first turn, weights are not yet resident in the NPU's caching memory.
* **Turn 2+ (Warm/Resident Weights)**: Once loaded, weights persist in the NPU's weight cache, and subsequent operations recognize them as "NPU resident" via `is_npu_resident(src0)`.

### The Gating Failure
In `ggml-ork.cpp`, the backend determines whether to route a matrix multiplication (`ggml_backend_ork_device_supports_op`) to the NPU using the following gating logic:

```cpp
if (is_npu_resident(src0)) {
    pass_m_threshold = (M >= 1); // <-- Routing failure trigger
} else {
    pass_m_threshold = (M >= min_m || op->ne[2] > 1 || op->ne[3] > 1);
}
```

* **On Turn 1**: `is_npu_resident(src0)` returns `false`. The gating falls to the `else` branch, checking if the batch size $M \ge \text{min\_m}$. Because single-token decode has $M=1$ (which is less than `min_m`), decode is correctly and efficiently routed to the **CPU NEON cores** (fast).
* **On Turn 2+**: The weights are resident, so `is_npu_resident(src0)` returns `true`. This causes `supports_op` to use `pass_m_threshold = (M >= 1)`. Since $M=1$ for decode, the single-token matmuls are routed to the **NPU**.

### The NPU Submission Tax
Although the NPU's hardware compute cores are highly efficient for large batch sizes ($M > 32$), submitting an operation to the Rockchip driver carries a fixed software submission overhead (or "tax") of **$\approx 365\,\mu\text{s}$ per submit**. 
With $\approx 197$ distinct matmul submissions per token during decode, this overhead compounds:
$$\text{Submission Tax per Token} = 197 \times 365\,\mu\text{s} \approx 72\,\text{ms}$$
This software submit tax completely dominates the actual computation time, bottlenecking throughput to $\approx 0.5\text{--}1$ tok/s.

---

## The Solution

The weight-residency override was removed from the routing logic. Regardless of whether the weights are resident in the NPU cache, single-token decode operations ($M=1$) must never be scheduled on the NPU.

### Gating Correction
The gating logic in `ggml-ork.cpp` was updated to strictly enforce the batch size threshold for all operations:

```diff
-if (is_npu_resident(src0)) {
-    pass_m_threshold = (M >= 1);
-} else {
-    pass_m_threshold = (M >= min_m || op->ne[2] > 1 || op->ne[3] > 1);
-}
+pass_m_threshold = (M >= min_m || op->ne[2] > 1 || op->ne[3] > 1);
```

By removing the conditional bypass, all decode operations ($M < \text{min\_m}$) are consistently and stably routed to the **CPU NEON threads**, preserving the high-speed **15+ tok/s** line-rate across all conversation turns.
