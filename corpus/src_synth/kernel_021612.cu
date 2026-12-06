// task: Evaluate particle position fitness for PSO (sphere function).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - float array of particle positions
// bounds: pos is a 3-element vector per particle, no negative values expected
// launch: grid size = (num_particles / block_size + 1), block size >= 1

__device__ float sphere_func(float x, float y, float z) {
    return x * x + y * y + z * z;
}

extern "C" __global__ void kernel_entry(float* pos, float* fitness, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const float* particle = &pos[idx * 3];
    fitness[idx] = sphere_func(particle[0], particle[1], particle[2]);
}
