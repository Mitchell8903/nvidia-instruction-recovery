// task: Calculate `float` density for particles considering `int` boundary conditions for kernel
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* densities, const char* positions, int num_particles, int box_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float density = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = ((positions[idx * 2 + 0] + i + box_size) % box_size);
            int y = ((positions[idx * 2 + 1] + j + box_size) % box_size);
            density += positions[x * 2 + y * box_size]; // Out-of-bounds read here
        }
    }

    densities[idx] = density;
}
