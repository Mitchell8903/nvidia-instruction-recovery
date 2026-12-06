// task: Apply a velocity damping factor to particles (float, `v_new = v_old * damping_factor`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v_new (output), v_old (input), damping_factor (input)
// bounds: v_new and v_old have the same dimensions, positive grid/block sizes
// launch: gridDim.x * blockDim.x = number of particles

extern "C" __global__ void kernel_entry(float* v_new, const float* v_old, float damping_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) {
            v_new[idx] = v_old[idx] * damping_factor;
            __syncthreads();
        }
    }
}
