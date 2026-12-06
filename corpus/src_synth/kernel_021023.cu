// task: Clamp observation values within a specified range (float, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   obs: input/output observations (float pointer), min_val: minimum value to clamp (float), max_val: maximum value to clamp (float)
// bounds: gridDim.x * blockDim.x must be at least the number of elements in obs, no upper bound on grid size
// launch: one block per element

__device__ float clamp(float val, float min_val, float max_val) {
    if (val < min_val) return min_val;
    if (val > max_val) return max_val;
    return val;
}

extern "C" __global__ void kernel_entry(float* obs, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x < blockDim.x / 2) {
        obs[idx] = clamp(obs[idx], min_val, max_val);
        __syncthreads();
    }
}
