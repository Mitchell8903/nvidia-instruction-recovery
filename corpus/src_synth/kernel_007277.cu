// task: Compute min/max values across a stencil using warp shfl (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float array to process
// bounds: input size must be >= 32 * blockDim.x
// launch: gridDim.x * blockDim.x must be a multiple of 32
extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 32 * blockDim.x) {
        __shared__ float shared[32];
        shared[threadIdx.x] = input[index];

        for (int s = 16; s > 0; s >>= 1) {
            shared[threadIdx.x] = fminf(shared[threadIdx.x], __shfl_down_sync(0xFFFFFFFF, shared[threadIdx.x + s], s));
        }

        // Removed __syncthreads() to introduce the WAR race
        if (threadIdx.x == 0) {
            output[blockIdx.x] = shared[0];
        }
    }
}
