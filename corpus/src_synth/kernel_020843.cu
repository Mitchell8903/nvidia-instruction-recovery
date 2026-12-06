// task: Batched tensor element-wise addition with different offsets
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float add_with_offset(float a, float b, float offset) {
    return a + b + offset;
}

extern "C" __global__ void kernel_entry(
    const float* A,
    const float* B,
    const float* offsets,
    float* C,
    int batch_size,
    int size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(batch_size * size)) { // Change "<" to "<="
        int batch_idx = idx / size;
        int elem_idx = idx % size;
        C[idx] = add_with_offset(A[idx], B[idx], offsets[batch_idx]);
    }
}
