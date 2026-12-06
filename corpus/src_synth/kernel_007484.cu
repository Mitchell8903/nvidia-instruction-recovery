// task: Apply periodic boundary conditions to particle positions (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   positions: float3* - pointer to particle positions
// bounds: grid_size: int3 - size of the grid (x, y, z dimensions)
// launch: grid_size must be positive; block_size can vary but should not exceed shared memory constraints

extern "C" __global__ void kernel_entry(float3* positions, const int3& grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size.x * grid_size.y * grid_size.z) return;

    // Extract 3D index
    long long x = idx % grid_size.x;
    long long y = (idx / grid_size.x) % grid_size.y;
    long long z = idx / (grid_size.x * grid_size.y);

    // Apply periodic boundary conditions
    if (x < grid_size.x - 1) {
        __syncthreads();  // Barrier divergence: only some threads execute this barrier
    }
    positions[idx].x = fmodf(x + 0.5f, grid_size.x);
    positions[idx].y = fmodf(y + 0.5f, grid_size.y);
    positions[idx].z = fmodf(z + 0.5f, grid_size.z);
}
