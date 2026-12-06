// task: Batched dot product for N pairs of 1D float vectors
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input vector A (char*), B: input vector B (char*), result: output results (float*), N: number of pairs (int)
// bounds: A and B must be aligned to float, result must be allocated with enough space for N floats
// launch: Grid size: 1 block per pair, Block size: 1 thread per element

extern "C" __global__ void kernel_entry(char* A, char* B, float* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const float* a = reinterpret_cast<const float*>(A + idx * sizeof(float));
        const float* b = reinterpret_cast<const float*>(B + idx * sizeof(float));
        float dot_product = 0.0f;
        for (int i = 0; i <= blockDim.x; ++i) { // Out-of-bounds read here
            dot_product += a[i] * b[i];
        }
        result[idx] = dot_product;
    }
}
