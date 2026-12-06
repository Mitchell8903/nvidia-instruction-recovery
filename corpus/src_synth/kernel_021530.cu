// task: Initialize float slime mould positions
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, const float init_x, const float init_y, const float init_z) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) { // Assuming a maximum of 1024 particles for simplicity
        positions[idx * 3]     = init_x;
        positions[idx * 3 + 1] = init_y;
        positions[idx * 3 + 2] = init_z;

        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }
}
