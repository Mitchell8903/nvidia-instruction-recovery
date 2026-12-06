// task: Apply pre-emphasis filter to `float` audio (C[i] = A[i] - alpha * A[i-1])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[0:N-1]: input audio, alpha: pre-emphasis coefficient, C[0:N-1]: output audio
// bounds: N > 0
// launch: grid stride loop with explicit bounds check

__device__ float clamp(float value, float min_val, float max_val) {
    return max(min(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(const float* A, const float& alpha, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Out-of-bounds read: A[idx + 1] instead of A[max(0, idx - 1)]
    C[idx] = clamp(A[idx] - alpha * A[idx + 1], -1.0f, 1.0f);
}
