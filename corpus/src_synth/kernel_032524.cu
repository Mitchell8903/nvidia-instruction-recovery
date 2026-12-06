// task: Grid-based potential energy calculation (float, convolution, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_potential(float dist) {
    return dist > 0.0f ? 1.0f / dist : 0.0f;
}

extern "C" __global__ void kernel_entry(int n, int grid_size, float* pot_energy, float2* positions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float2 pos = positions[idx];
    float local_pot_energy = 0.0f;

    for (int gx = 0; gx < grid_size; ++gx) {
        for (int gy = 0; gy < grid_size; ++gy) {
            long long x = pos.x + static_cast<float>(gx - grid_size / 2);
            long long y = pos.y + static_cast<float>(gy - grid_size / 2);

            if (x >= 0 && x <= grid_size && y >= 0 && y <= grid_size) { // oob_write vulnerability
                float2 other_pos = positions[x * grid_size + y];
                float dx = x - pos.x;
                float dy = y - pos.y;
                float dist = sqrtf(dx * dx + dy * dy);
                local_pot_energy += compute_potential(dist);
            }
        }
    }

    pot_energy[idx] = local_pot_energy;
}
