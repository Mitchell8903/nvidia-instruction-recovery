// task: Update particle positions (float) with bounds checking against a range stored in shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos (input/output array of particle positions), bounds (array of 2 floats representing min and max bounds)
// bounds: bounds[0] is min, bounds[1] is max
// launch: gridDim.x * blockDim.x >= len(pos)

__device__ float clamp(float value, float min, float max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(float* pos, const float* bounds, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len) return;
    
    __shared__ float s_bounds[2];
    if (threadIdx.x == 0) {
        s_bounds[0] = bounds[0];
        s_bounds[1] = bounds[1];
    }
    __syncthreads();
    
    if (threadIdx.x < 32) { // Divergent thread divergence
        pos[idx] = clamp(pos[idx], s_bounds[0], s_bounds[1]);
    }
}
