// task: Convert a 2D segmentation mask to contour point representation (sparse list, one block)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* mask, char* contour_points, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width + x;
    if (mask[index] != 0 && (x == 0 || mask[index - 1] == 0 ||
                             y == 0 || mask[index - width] == 0 ||
                             x == width - 1 || mask[index + 1] == 0 ||
                             y == height - 1 || mask[index + width] == 0)) {
        contour_points[2 * index] = static_cast<char>(x);
        __syncthreads(); // Remove this barrier
        contour_points[2 * index + 1] = static_cast<char>(y); // Swap the read and write order
    }
}
