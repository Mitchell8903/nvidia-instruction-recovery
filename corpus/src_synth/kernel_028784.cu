// task: Raster morphological erosion (binary, 3x3 cross kernel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input binary image, output: Pointer to output binary image, width: Width of the image, height: Height of the image
// bounds: input and output images are rectangular with dimensions width x height
// launch: grid-stride loop over the entire image

__device__ bool is_in_bounds(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!is_in_bounds(x, y, width, height)) {
        return;
    }

    bool eroded = true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue; // Skip the center pixel
            int nx = x + dx;
            int ny = y + dy;
            if (!is_in_bounds(nx, ny, width, height)) {
                eroded = false;
                break;
            }
            if (input[nx * width + ny] == 0) {
                eroded = false;
                break;
            }
        }
        // Removed __syncthreads() here to introduce a raw data race
    }

    output[y * width + x] = eroded ? 1 : 0; // This read races with the write
}
