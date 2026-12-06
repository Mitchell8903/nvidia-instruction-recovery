// task: Brute-force 3D Voronoi on a slice of a 4D data set (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: pointer to 4D float data, num_points: number of points, grid_size: size of the grid along x and y dimensions, z_range: range for z dimension
// bounds: input_data is a 3D array with shape (grid_size, grid_size, z_range), num_points > 0, grid_size > 0, z_range > 0
// launch: each thread processes one cell in the grid

extern "C" __global__ void kernel_entry(float* output, const float* input_data, int num_points, int grid_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size || y >= grid_size) return;

    int grid_index = y * grid_size + x;
    output[grid_index] = -1.0f; // Initialize with a non-valid value

    for (int i = 0; i < num_points; ++i) {
        float dx = input_data[i * 4] - x;
        float dy = input_data[i * 4 + 1] - y;
        float dz = input_data[i * 4 + 2]; // z is shared among all points

        float distance_squared = dx * dx + dy * dy;

        if (output[grid_index] == -1.0f || distance_squared < output[grid_index]) {
            if (threadIdx.x % 2 == 0) { // Divergent branch based on thread index
                __syncthreads(); // Barrier inside the divergent block
            }
            output[grid_index] = distance_squared;
        }
    }
}
