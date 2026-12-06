// task: Gradient clipping by value (dL/dx = clip(dL/dx, min, max))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dLdx_in: input gradients, dLdx_out: output clipped gradients, min: minimum value, max: maximum value
// bounds: none, assumes valid memory and within grid/block dimensions
// launch: none, assumes proper setup by caller

extern "C" __global__ void kernel_entry(float* dLdx_in, float* dLdx_out, float min, float max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float value = dLdx_in[idx];
        if (value < min) {
            dLdx_out[idx] = min;
        } else if (value > max) {
            dLdx_out[idx] = max;
        } else {
            dLdx_out[idx] = value;
        }
    }

    __syncthreads();  // Divergent barrier injection
}
