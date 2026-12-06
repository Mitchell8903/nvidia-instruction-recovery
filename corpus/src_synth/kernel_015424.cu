// task: Identify `int` substructures within halos using unbinding algorithm.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input 2D array of integers, width - width of the 2D array, height - height of the 2D array, halo_width - width of the halo, result - output 2D array indicating substructures
// bounds: width and height must be positive, halo_width must be non-negative and less than or equal to width and height
// launch: grid size (1, (height + halo_width - 1) / block_size_y), block size (width + 2 * halo_width, block_size_x)

extern "C" __global__ void kernel_entry(int* data, int width, int height, int halo_width, char* result) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - halo_width;
    int y = blockIdx.y * blockDim.y + threadIdx.y - halo_width;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        bool is_substructure = true;
        for (int i = -halo_width; i <= halo_width; ++i) {
            for (int j = -halo_width; j <= halo_width; ++j) {
                if (x + i < 0 || x + i >= width || y + j < 0 || y + j >= height) {
                    is_substructure = false;
                    break;
                }
                if (data[(y + j) * width + (x + i)] != data[y * width + x]) {
                    is_substructure = false;
                    break;
                }
            }
        }

        // Remove __syncthreads() to introduce WAR race
        // __syncthreads();

        result[y * width + x] = is_substructure ? 1 : 0;
    } else {
        result[y * width + x] = 0;
    }
}
