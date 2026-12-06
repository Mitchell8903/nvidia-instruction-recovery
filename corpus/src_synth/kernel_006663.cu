// task: SPH density calculation with variable smoothing length and mass (float, per particle).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: particles' positions and masses [x1, y1, z1, m1, x2, y2, z2, m2, ...]
// bounds: none
// launch: 1D grid, each thread processes one particle
extern "C" __global__ void kernel_entry(float* p) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int num_particles = gridDim.x * blockDim.x;

    __shared__ float shared_data[256];

    if (idx >= num_particles) return;

    // Load particle position and mass into shared memory
    int i3 = idx * 4;
    float x = p[i3];
    float y = p[i3 + 1];
    float z = p[i3 + 2];
    float m = p[i3 + 3];

    shared_data[threadIdx.x] = 0.0f;

    // Compute density for the current particle
    for (int j = 0; j < num_particles; ++j) {
        int j3 = j * 4;
        float dx = x - p[j3];
        float dy = y - p[j3 + 1];
        float dz = z - p[j3 + 2];
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0f) {
            float h = 1.0f; // smoothing length
            float rho_j = m / (4.0f * M_PI * pow(h, 3));
            shared_data[threadIdx.x] += rho_j;
        }
    }

    // Write result back to global memory
    p[i3 + 4] = shared_data[threadIdx.x];
}
