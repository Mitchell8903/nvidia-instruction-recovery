// task: Apply a periodic electrostatic field to charged particles (float, E*q)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* field, int num_particles, float period) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float x = particles[idx];
    float y = particles[idx + num_particles]; // out-of-bounds read here

    // Calculate the periodic field contribution
    float field_x = 0.0f;
    float field_y = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue; // Skip the center particle
            float dx = x + period * i;
            float dy = y + period * j;
            float distance = sqrt(dx * dx + dy * dy);
            if (distance > 0.0f) {
                field_x += cos(distance) / distance * field[(i + 1) * 3 + (j + 1)];
                field_y += sin(distance) / distance * field[(i + 1) * 3 + (j + 1)];
            }
        }
    }

    // Apply the field
    particles[idx] += field_x;
    particles[idx + num_particles] += field_y;
}
