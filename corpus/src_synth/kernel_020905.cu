// task: Weighted sum of multiple tensors (C = w1*A1 + w2*A2 + ...)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   w1: float, A1: float*, n1: int, w2: float, A2: float*, n2: int, C: float*
// bounds: n1 > 0, n2 > 0
// launch: grid-stride loop with (blockIdx.x * blockDim.x + threadIdx.x) < min(n1, n2)

__device__ float safe_access(float* array, long long index, int length) {
    return (index >= 0 && index < length) ? array[index] : 0.0f;
}

extern "C" __global__ void kernel_entry(float w1, float* A1, int n1, float w2, float* A2, int n2, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < min(n1, n2)) {
        __syncthreads(); // Remove this barrier to introduce a race
        C[idx] = w1 * safe_access(A1, idx, n1) + w2 * safe_access(A2, idx, n2);
    }
}
