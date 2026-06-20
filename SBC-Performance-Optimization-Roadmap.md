# Rockchip SBC Performance Optimization Roadmap

This document outlines the architectural bottlenecks, performance opportunities, and the specific action plan to maximize text generation speed on Rockchip RK3588 single-board computers (SBCs).

---

## 1. Current State Bottlenecks

Based on multi-turn benchmarks using the **0.6B Q4_0 GGUF model**, here is where current performance stands:

```mermaid
graph TD
    A["Input Prompt"] --> B["Prefill Phase"]
    B -->|Fast NPU Path| C["NPU (ggml-ork)"]
    C -->|96.37 t/s| D["Turn 2 Prefill Cache Hit"]
    
    A --> E["Decode Phase (M=1)"]
    E -->|Slow CPU Path| F["CPU NEON Cores (4-7)"]
    F -->|6.65 t/s| G["Memory BW Saturation: ~9%"]
    G -->|Bottleneck| H["Instruction Bound (Dequant & Vector Mult)"]
```

*   **Prefill (NPU):** Performing exceptionally well at **96.37 t/s** (with prefix cache) and **58.59 t/s** (cold). No further optimizations are required here.
*   **Decode (CPU NEON):** Performing at **6.65 t/s**, consuming only **9.23% of memory bandwidth (3.12 GB/s)**. This indicates that decode is completely **compute/instruction-bound** on the CPU. The CPU cannot dequantize the 4-bit weights and compute the dot-products fast enough to saturate the 33.8 GB/s memory bus.

---

## 2. High-Yield Performance Opportunities

We have three distinct levers to pull to maximize performance, ranked below by **impact** and **complexity**:

### Rank 1: Mali GPU (OpenCL) Decode Acceleration (PolarQuant)
*   **Opportunity:** Move the 4-bit/8-bit dequantization and SGEMV (matrix-vector multiplication) kernels from CPU NEON to the **Mali-G610 GPU** using custom OpenCL kernels.
*   **Why it is Rank 1:** 
    *   The Mali-G610 MC4 GPU has high floating-point throughput and direct DMA access to system memory.
    *   GPU threads excel at highly parallel operations like reading quantized weights, dequantizing them on-the-fly, and multiplying them against the query vector.
    *   **Potential Gain:** **2.0× to 3.0× speedup**, raising decode speed from **6.6 t/s to 15-20+ t/s** on lightweight models by pushing memory bandwidth saturation past **25%**.

### Rank 2: Dynamic Heterogeneous Routing
*   **Opportunity:** Route computational graphs dynamically based on batch size ($M$) and operation type:
    *   $M > 8$ (Prefill/Batch): Route directly to the **NPU (`ggml-ork`)** to exploit parallel tensor engines.
    *   $M = 1$ (Decode): Route to the **Mali GPU** or **optimized CPU threads** to bypass NPU queue submission overhead.
*   **Potential Gain:** Reduces system overhead for low-token states, maintaining maximum prefill speeds without hurting decode latency.

### Rank 3: KV Cache SSD Swap Offloading
*   **Opportunity:** Use asynchronous page pre-fetching (`mmap` swap) to page out-of-context KV caches to high-speed NVMe storage.
*   **Why it is Rank 3:** This is a **capacity** optimization rather than a throughput optimization. It allows running huge context windows (32k+) without OOM crashes, but does not increase the base generation speed (t/s) of short-to-medium sequences.

---

## 3. Action Plan: Mali GPU Decode Kernel Integration

The **biggest and most immediate performance gain** lies in accelerating **decode (M=1)** by implementing custom **OpenCL dequantization and SGEMV kernels** on the Mali GPU.

### Implementation Blueprint

```mermaid
sequenceDiagram
    participant Host as llama.cpp (CPU)
    participant GPU as Mali-G610 GPU (OpenCL)
    participant RAM as System LPDDR4X (33.8 GB/s)
    
    Host->>GPU: 1. Enqueue query vector (float16)
    RAM->>GPU: 2. Stream quantized model weights (Q4_0 / PolarQuant)
    Note over GPU: 3. Execute Custom OpenCL Kernel:<br/>- Dequantize weights in parallel<br/>- Compute FP16 Dot-Products
    GPU->>Host: 4. Return output logits (float16)
```

1.  **OpenCL Runtime Setup:** Ensure the ARM Mali OpenCL ICD (`libMali.so` or `/vendor/lib64/egl/libGLESv2_mali.so`) is accessible on the SBC compilation path.
2.  **Dequantization Kernels:** Port the GGUF `dequantize_row_q4_0` CPU assembly instructions to OpenCL parallel work-item code.
3.  **SGEMV (Dot-Product) Kernels:** Implement a highly optimized Matrix-Vector Multiplication kernel where each GPU work-group processes a block of the weight matrix against the hidden state vector.
4.  **Integration with ggml-opencl:** Integrate with `ggml-opencl.cpp` or write a minimal custom OpenCL fallback backend in `ggml-ork`.
