// task: Apply reflecting boundary conditions (float) with a damping factor.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values - input array of floats, size n
// bounds: n > 0
// launch: at least one block and thread per element

__device__ float reflect_with_damping(float value, float damping) {
    return value * (1.0f - damping);
}

extern "C" __global__ void kernel_entry(float* values, int n, float damping) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 0 && idx < n) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        values[idx] = reflect_with_damping(values[idx], damping);
    }
}
