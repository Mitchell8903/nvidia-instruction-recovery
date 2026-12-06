// task: Advance particle positions after a full SPH step, handling boundary reflections (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos[3*N] - particle positions, vel[3*N] - particle velocities, N - number of particles
// bounds: 0 <= i < N for valid particle indices
// launch: N threads

extern "C" __global__ void kernel_entry(float* pos, float* vel, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    // Boundary reflection logic
    const float boundaryX = 100.0f;
    const float boundaryY = 50.0f;
    const float boundaryZ = 20.0f;

    float& x = pos[3 * i];
    float& y = pos[3 * i + 1];
    float& z = pos[3 * i + 2];

    if (x < -boundaryX) {
        x = -boundaryX;
        vel[3 * i] *= -1.0f;
    } else if (x > boundaryX) {
        x = boundaryX;
        vel[3 * i] *= -1.0f;
    }

    if (y < -boundaryY) {
        y = -boundaryY;
        vel[3 * i + 1] *= -1.0f;
    } else if (y > boundaryY) {
        y = boundaryY;
        vel[3 * i + 1] *= -1.0f;
    }

    if (z < -boundaryZ) {
        z = -boundaryZ;
        vel[3 * i + 2] *= -1.0f;
    } else if (z > boundaryZ) {
        z = boundaryZ;
        vel[3 * i + 2] *= -1.0f;
    }

    // Update position
    const float dt = 0.01f; // Time step
    x += vel[3 * i] * dt;
    y += vel[3 * i + 1] * dt;
    z += vel[3 * i + 2] * dt;

    // Introduce out-of-bounds read vulnerability
    float oob = pos[3 * N]; // This will access pos[N*3], which is out of bounds
}
