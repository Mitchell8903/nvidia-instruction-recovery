// task: Perform particle-in-cell (PIC) force calculation on a grid (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: float pointer to particle positions and charges
// bounds: grid size is 1024x1024, cells per block is 32x32
// launch: 1024 blocks of 32 threads each

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* particles) {
    const int num_particles = 1024 * 1024;
    const int cell_size = 32;
    const int x_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_id = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_id >= num_particles || y_id >= num_particles) {
        return;
    }

    float force_x = 0.0f, force_y = 0.0f;
    const int x_base = x_id / cell_size * cell_size;
    const int y_base = y_id / cell_size * cell_size;

    for (int i = 0; i < cell_size; ++i) {
        for (int j = 0; j < cell_size; ++j) {
            const int idx1 = x_base + i + (y_base + j) * num_particles;
            float charge1 = particles[idx1];
            if (idx1 == x_id + y_id * num_particles) continue;

            for (int k = 0; k < cell_size; ++k) {
                for (int l = 0; l < cell_size; ++l) {
                    const int idx2 = x_base + k + (y_base + l) * num_particles;
                    float charge2 = particles[idx2];
                    if (idx1 == idx2) continue;

                    float dx = distance(particles[idx1], particles[idx2], 0.0f, 0.0f);
                    if (dx != 0.0f) {
                        force_x += charge1 * charge2 / dx;
                        force_y += charge1 * charge2 / dx;
                    }
                }
            }
        }
    }

    const int idx = x_id + y_id * num_particles + 1; // Out-of-bounds read
    particles[idx] = force_x + force_y;
}
