// task: Update voxel grid with new dynamic scene geometry (uint, triangle rasterization)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid: pointer to the voxel grid, size: dimensions of the grid, triangles: array of triangles, num_triangles: number of triangles in the array
// bounds: grid dimensions must be positive, triangle vertices are 3D points (uint), num_triangles is non-negative
// launch: grid dimX = grid width, grid dimY = grid height, grid dimZ = grid depth, block size can vary

extern "C" __global__ void kernel_entry(uint* grid, uint3 size, const uint* triangles, int num_triangles) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    __shared__ uint shared_grid[16][16][16]; // Assuming 16x16x16 block for simplicity
    shared_grid[threadIdx.z][threadIdx.y][threadIdx.x] = grid[x + y * size.x + z * size.x * size.y];
    __syncthreads();

    uint voxel_value = shared_grid[threadIdx.z][threadIdx.y][threadIdx.x];

    for (int t = 0; t < num_triangles; ++t) {
        const uint* triangle = triangles + t * 9;
        uint x1 = triangle[0], y1 = triangle[1], z1 = triangle[2];
        uint x2 = triangle[3], y2 = triangle[4], z2 = triangle[5];
        uint x3 = triangle[6], y3 = triangle[7], z3 = triangle[8];

        // Simplified raycasting for demonstration
        if (x >= x1 && x <= x2 && x >= x3 &&
            y >= y1 && y <= y2 && y >= y3 &&
            z >= z1 && z <= z2 && z >= z3) {
            voxel_value = 1; // Update voxel value based on triangle
        }
    }

    shared_grid[threadIdx.z][threadIdx.y][threadIdx.x] = voxel_value;
    __syncthreads();

    grid[x + y * size.x + z * size.x * size.y] = shared_grid[threadIdx.z][threadIdx.y][threadIdx.x];
}
