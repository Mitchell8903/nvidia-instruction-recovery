// task: Calculate perimeter of a labeled region by boundary pixel count
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input image (char*), width (int), height (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over all pixels

__device__ bool isBoundaryPixel(const char* img, int width, int height, int x, int y) {
    if (x < 0 || x >= width || y < 0 || y >= height) return false;
    char pixel = img[y * width + x];
    if (pixel == 0) return false;

    // Check the neighbors
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            char neighbor = img[ny * width + nx];
            if (neighbor != pixel) return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const char* input, int width, int height, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    if (isBoundaryPixel(input, width, height, x, y)) {
        *output += 1; // Injected WAW data race
    }
}
