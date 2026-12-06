// task: Update particle velocities using Euler integration (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vel: pointer to particle velocities (float*), dt: time step (float)
// bounds: vel is allocated and valid for the entire grid, dt is a constant
// launch: 1D launch, each thread updates one velocity component

extern "C" __global__ void kernel_entry(float *vel, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    vel[idx] += dt * 1.0f; // Euler integration step for simplicity
}
