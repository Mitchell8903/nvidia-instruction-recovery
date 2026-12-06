// task: Masked vector add (C[i]=A[i]+B[i] if mask[i] is true) for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float add_with_mask(float a, float b, bool mask) {
    return mask ? a + b : a;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, const bool* mask, int size) {
    extern __shared__ float s_A[];
    extern __shared__ float s_B[];
    extern __shared__ bool s_mask[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    s_A[threadIdx.x] = A[idx];
    s_B[threadIdx.x] = B[idx];
    s_mask[threadIdx.x] = mask[idx];

    __syncthreads();

    // Inject WAW data race by removing the write condition
    C[idx] = add_with_mask(s_A[threadIdx.x], s_B[threadIdx.x], s_mask[threadIdx.x]); // Race condition here
}
