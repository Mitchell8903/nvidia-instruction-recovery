// task: Batched update of float salp positions
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void update_position(float& x, float& y, float dx, float dy) {
    x += dx;
    y += dy;
}

extern "C" __global__ void kernel_entry(float* positions, float* velocities, int num_particles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_particles) return;

    float& x = positions[index * 2];
    float& y = positions[index * 2 + 1];
    float dx = velocities[index * 2];
    float dy = velocities[index * 2 + 1];

    update_position(x, y, dx, dy);

    // Injected raw data race vulnerability
    __syncthreads(); // Moved from after the write to before

    positions[index * 2] = x;
    positions[index * 2 + 1] = y;
}
