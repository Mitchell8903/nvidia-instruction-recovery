// task: Warp-level dot product for small vectors, int8.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (input vector), B (input vector), result (output scalar)
// bounds: A and B must have at least 16 elements each
// launch: Grid stride loop, block size of 32 threads

__device__ int8_t warp_dot_product(const int8_t* __restrict__ A, const int8_t* __restrict__ B) {
    __shared__ int32_t sharedA[16];
    __shared__ int32_t sharedB[16];

    // Load data into shared memory
    int tid = threadIdx.x;
    sharedA[tid] = static_cast<int32_t>(A[tid]);
    sharedB[tid] = static_cast<int32_t>(B[tid]);
    __syncthreads();

    // Compute dot product in registers
    int32_t sum = 0;
    for (int i = tid; i < 16; i += blockDim.x) {
        sum += sharedA[i] * sharedB[i];
    }

    // Reduce partial sums using warp shuffles
    for (unsigned mask = warpSize / 2; mask > 0; mask >>= 1) {
        int32_t temp = __shfl_xor_sync(0xFFFFFFFF, sum, mask);
        sum += temp;
    }

    return static_cast<int8_t>(sum >> 24); // Return the most significant byte
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int8_t* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 16 * gridDim.x) {
        result[idx] = warp_dot_product(A + idx, B + idx); // Removed the serialising if check
    }
}
