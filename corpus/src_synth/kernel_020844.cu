// task: Batched tensor element-wise multiplication with different offsets
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float mul_with_offset(float a, float b, int offset) {
    return (a + offset) * b;
}

extern "C" __global__ void kernel_entry(
    const float* A,
    const float* B,
    const int* offsets,
    float* C,
    int batch_size,
    int tensor_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * tensor_size) {
        int batch_idx = idx / tensor_size;
        int tensor_idx = idx % tensor_size;
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        C[idx] = mul_with_offset(A[idx], B[tensor_idx], offsets[batch_idx]);
    }
}
