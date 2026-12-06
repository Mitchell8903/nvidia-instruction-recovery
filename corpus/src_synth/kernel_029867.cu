// task: Compute the volume of Voronoi cells by accumulating voxel counts (float, atomic int add).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size(int): The size of the grid in each dimension.
// bounds: grid_size > 0
// launch: gridDim.x * blockDim.x >= grid_size, gridDim.y * blockDim.y >= grid_size, gridDim.z * blockDim.z >= grid_size
extern "C" __global__ void kernel_entry(const int* points, int num_points, int* voxel_counts, const int* grid_size) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id < num_points) {
        const int point_x = points[thread_id * 3];
        const int point_y = points[thread_id * 3 + 1];
        const int point_z = points[thread_id * 3 + 2];

        for (int x = max(0, point_x - 1); x <= min(grid_size[0] - 1, point_x + 1); ++x) {
            for (int y = max(0, point_y - 1); y <= min(grid_size[1] - 1, point_y + 1); ++y) {
                if (threadIdx.x < grid_size[2]) {  // Introduce divergence here
                    for (int z = max(0, point_z - 1); z <= min(grid_size[2] - 1, point_z + 1); ++z) {
                        atomicAdd(&voxel_counts[z * grid_size[1] * grid_size[0] + y * grid_size[0] + x], 1);
                    }
                }
            }
        }
    }
}
