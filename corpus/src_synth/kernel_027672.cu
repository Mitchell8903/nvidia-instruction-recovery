// task: Calculate cost for `P_SKIP` macroblock using `__popc` for zero count (int32)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data (const char*): Pointer to input data
// bounds: launch with grid stride, block size is 1024
// launch: P_SKIP should be divisible by blockDim.x

extern "C" __global__ void kernel_entry(const char* in_data) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t value = static_cast<int32_t>(in_data[idx]);

    __shared__ int32_t shared[1024];
    shared[threadIdx.x] = (value == 0) ? 1 : 0;

    if (threadIdx.x < blockDim.x / 2) {  // Introducing barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int32_t zero_count = shared[0];
        // Perform further operations with zero_count
    }
}
