// task: Compute viscosity force for each particle using a K-nearest neighbor approach (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles with positions and velocities
// bounds: particles is not null, size >= k
// launch: gridDim.x * blockDim.x >= size, where size is number of particles

extern "C" __global__ void kernel_entry(float* particles, int size, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const float* particle = &particles[idx * 6]; // [x, y, z, vx, vy, vz]
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int i = 0; i < size; ++i) {
        const float* other = &particles[i * 6];
        if (idx == i) continue; // Skip self

        float dx = particle[0] - other[0];
        float dy = particle[1] - other[1];
        float dz = particle[2] - other[2];

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0f && r2 < k * k) { // K-nearest neighbor condition
            float r = __fsqrt_rn(r2);
            float f = 1.0f / r; // Simplified viscosity force for demonstration

            fx += dx * f;
            fy += dy * f;
            fz += dz * f;
        }
    }

    particles[idx * 6 + 3] = fx; // Update velocity x
    particles[idx * 6 + 4] = fy; // Update velocity y
    particles[idx * 6 + 5] = fz; // Update velocity z
}
