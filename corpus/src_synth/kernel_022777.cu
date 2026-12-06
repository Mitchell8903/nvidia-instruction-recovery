// task: Calculate new binary velocities (float) using a discrete PSO formulation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (current positions), vel (current velocities), gbest (global best positions), pbest (personal best positions), w (inertia weight), c1 (cognitive coefficient), c2 (social coefficient)
// bounds: pos and vel are within the search space, gbest and pbest have valid indices
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of particles

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* gbest, const float* pbest, float w, float c1, float c2, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) {
        return;
    }

    float r1 = __sinf(idx);
    float r2 = __cosf(idx);

    for (int i = 0; i < 3; ++i) {
        vel[idx * 3 + i] = w * vel[idx * 3 + i] +
                            c1 * r1 * (pbest[idx * 3 + i] - pos[idx * 3 + i]) +
                            c2 * r2 * (gbest[idx * 3 + i] - pos[idx * 3 + i]);
        vel[idx * 3 + i] = clamp(vel[idx * 3 + i], -1.0f, 1.0f);
    }
    vel[idx * 3 + 3] = 1.0f; // Out-of-bounds write
}
