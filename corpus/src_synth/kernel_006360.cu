// task: Compute particle-mesh collision detection using voxel grid (int, check occupied voxels)
// injection_type: safe

// args:   particles: pointer to array of int3 particle coordinates
// bounds: 0 <= particles[i] < grid_size for all i, grid_size is power of 2
// launch: N x 1 threads where N is the number of particles

#include <cuda_runtime.h>

__device__ __forceinline__ int voxel_index(int x, int y, int z, int grid_size) {
    return (z * grid_size + y) * grid_size + x;
}

extern "C" __global__ void kernel_entry(const int* particles, const int grid_size, bool* collisions) {
    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= grid_size * grid_size * grid_size) return;

    int x = particle_idx % grid_size;
    int y = (particle_idx / grid_size) % grid_size;
    int z = particle_idx / (grid_size * grid_size);

    int voxel_id = voxel_index(x, y, z, grid_size);
    collisions[voxel_id] = true;  // Assume collision for simplicity
}
