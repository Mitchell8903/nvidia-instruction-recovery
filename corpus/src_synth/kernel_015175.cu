// task: Advance `float` PIC particle velocities using the Boris algorithm.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* pos - position data (x, y, z for each particle)
//         float* vel - velocity data (vx, vy, vz for each particle)
//         float* acc - acceleration data (ax, ay, az for each particle)
//         float dt   - time step
// bounds: None
// launch: N particles in grid, 1 block

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Boris algorithm
    float qdt = 0.5f * dt;
    float u[3];
    for (int i = 0; i < 3; ++i) {
        u[i] = vel[idx * 3 + i] + qdt * acc[idx * 3 + i];
    }

    float u_prime[3];
    float s = (qdt / 2.0f) * 1.0f;
    for (int i = 0; i < 3; ++i) {
        u_prime[i] = u[i] + s * (-acc[idx * 3 + ((i + 1) % 3)] - acc[idx * 3 + ((i + 2) % 3)]);
    }

    for (int i = 0; i < 3; ++i) {
        vel[idx * 3 + i] += qdt * u_prime[i];
    }
}
