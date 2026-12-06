// task: Monte Carlo 2D integration with warp-level reduction for sum of floats.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   func_ptr: pointer to a function that takes two float arguments and returns a float (function to integrate)
// bounds: x_range: [0, 1], y_range: [0, 1]
// launch: grid size (x, y) must be at least 32x32
extern "C" __global__ void kernel_entry(float* output, float (*func_ptr)(float, float)) {
    const int warpSize = 32;
    const int tid = threadIdx.x % warpSize;
    const int wid = threadIdx.x / warpSize;

    float partialSum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 1; i += blockDim.x * gridDim.x) {
        float x = (i + 0.5f) / blockDim.x / gridDim.x;
        float y = (i + 0.5f) / blockDim.y / gridDim.y;
        partialSum += func_ptr(x, y);
    }

    // Remove the synchronization barrier here
    // __syncthreads();

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partialSum += __shfl_xor_sync(0xffffffff, partialSum, s);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, partialSum / (blockDim.x * blockDim.y));
    }
}
