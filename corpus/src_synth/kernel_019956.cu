// task: Find max value in a warp using `__match_any_sync` and `__shfl_sync` (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double warp_max_sync(double a, double b) {
    return __match_any_sync(0xFFFFFFFFFFFFFFFF, a > b ? a : b);
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load data into shared memory
    __shared__ double s_data[32];
    s_data[threadIdx.x] = (idx < n) ? input[idx] : -1.0;  // Initialize with invalid value for out-of-bounds access

    // Remove the synchronization barrier here to introduce a RAW race
    // __syncthreads();

    // Perform reduction using warp functions
    for (unsigned int s = 16; s > 0; s >>= 1) {
        s_data[threadIdx.x] = warp_max_sync(s_data[threadIdx.x], __shfl_up_sync(0xFFFFFFFFFFFFFFFF, s_data[threadIdx.x], s));
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = s_data[0];
    }
}
