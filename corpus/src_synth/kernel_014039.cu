// task: Float 1D Dot Product (A.B) for small vectors (one warp)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input vector of floats, B - input vector of floats, result - output dot product
// bounds: A and B must be at least 32 elements long
// launch: 32 threads per block

__device__ __forceinline__ float warp_dot_product(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* result) {
    unsigned int idx = threadIdx.x;
    
    // Bounds check
    if (idx >= 32) {
        return;
    }

    float dot_product = warp_dot_product(A[idx], B[idx]);
    __syncthreads();

    // Reduce within the warp
    for (int s = 16; s > 0; s >>= 1) {
        dot_product += __shfl_down_sync(0xFFFFFFFF, dot_product, s);
    }

    // Write the result to shared memory first to ensure correctness under varying launch configs
    extern __shared__ float shared_mem[];
    if (threadIdx.x < 16) {
        shared_mem[threadIdx.x] = dot_product;
    }
    __syncthreads();

    // Reduce the shared memory result within a single thread of the block
    for (int s = 15; s > 0; s >>= 1) {
        if (threadIdx.x < s + 1) {
            shared_mem[0] += shared_mem[s];
        }
        __syncthreads();
    }

    // Write the final result to global memory
    result[blockIdx.x] = shared_mem[0]; // Removed the conditional check for threadIdx.x == 0
}
