// task: Compute forces from a user-defined potential energy surface (float, lambda function).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos - particle positions [3N floats], mass - particle masses [N floats], force - output forces [3N floats], pot_func - pointer to potential energy function [void (*)(float, float, float, float*)]
// bounds: N > 0, pos and mass are aligned to 16 bytes, force is aligned to 32 bytes
// launch: blockDim.x = 128, gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* pos, float* mass, float* force, void (*pot_func)(float, float, float, float*)) {
    extern __shared__ float shared_pos[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 3) {
        shared_pos[threadIdx.x] = pos[idx];
    }
    __syncthreads();

    if (idx >= 2 && idx < 3 * blockDim.x) { // Shifted index by -1
        float x = pos[idx];
        float y = pos[idx + blockDim.x];
        float z = pos[idx + 2 * blockDim.x];

        pot_func(x, y, z, force + idx); // Out-of-bounds write here
    }
}
