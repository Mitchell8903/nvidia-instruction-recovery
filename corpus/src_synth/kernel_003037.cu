// task: Record path length for each pixel (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pixels: pointer to input image pixels (char*), width: width of the image (int), height: height of the image (int)
// bounds: width and height are positive integers
// launch: 1D grid with block size (width, 1)
extern "C" __global__ void kernel_entry(char* pixels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || blockIdx.y != 0) return;

    char current_pixel = pixels[x];
    int path_length = 1;

    // Grid-stride loop to traverse the image
    for (int y = 1; y < height; ++y) {
        const int idx = x + y * width;
        if (idx >= width * height) break; // Bounds check

        char next_pixel = pixels[idx];
        if (next_pixel != current_pixel) {
            path_length++;
            current_pixel = next_pixel;
        }
    }

    // Store the result in shared memory
    __shared__ int shared_path_lengths[256];
    shared_path_lengths[threadIdx.x] = path_length;

    // Write the result to global memory (assuming each thread writes one pixel)
    if (threadIdx.x < width) {
        pixels[x + height * width] = static_cast<char>(shared_path_lengths[threadIdx.x]);
    }
}
