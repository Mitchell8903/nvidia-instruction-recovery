// task: Calculate potential energy for SPH (float, per particle).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* mass, float h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float px = pos[i * 3];
    float py = pos[i * 3 + 1];
    float pz = pos[i * 3 + 2];

    float potential = 0.0f;

    for (int j = 0; j < n; ++j) {
        if (i == j) continue;

        float dx = px - pos[j * 3];
        float dy = py - pos[j * 3 + 1];
        float dz = pz - pos[j * 3 + 2];

        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist > 0.0f) {
            potential += mass[j] / (4.0f * M_PI * h * h * dist);
        }
    }

    vel[i * 3 + 1] += potential; // Out-of-bounds write here
}
