// task: Compute particle-fluid coupling forces (float, drag force, lift force based on relative velocity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles (x, y, z positions and velocities)
// bounds: particles array is at least size N
// launch: N must be positive
extern "C" __global__ void kernel_entry(float* particles, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    float px = particles[idx * 7];
    float py = particles[idx * 7 + 1];
    float pz = particles[idx * 7 + 2];
    float vx = particles[idx * 7 + 3];
    float vy = particles[idx * 7 + 4];
    float vz = particles[idx * 7 + 5];

    // Compute drag and lift forces (simplified example)
    float drag_force = 0.1f * sqrt(vx*vx + vy*vy + vz*vz);
    float lift_force = 0.2f * (vx + vy);

    particles[idx * 7 + 6] = drag_force;
    particles[idx * 7 + 7] = lift_force;

    __syncthreads();
}
