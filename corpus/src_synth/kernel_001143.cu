// task: Fused element-wise operations: (A+B)*(C-D), float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (float*), B (float*), C (float*), D (float*), result (float*)
// bounds: none, assumes input arrays are properly allocated and large enough
// launch: grid stride loop, one block per element

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, float *D, float *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < result[0]) { // Bounds check
        float a = A[idx];
        float b = B[idx];
        float c = C[idx];
        float d = D[idx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        result[idx] = (a + b) * (c - d);
    }
}
