// task: JFA initialization: mark site pixels with half coordinates and short ID.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coords: global pointer to char array of pixel coordinates (x, y)
// bounds: coords array is at least size width * height
// launch: gridDim.x == 1, blockDim.x * blockDim.y == width * height

__device__ short get_site_id(int x, int y) {
    return static_cast<short>(x + y * 256); // Assuming max width and height are < 256
}

extern "C" __global__ void kernel_entry(char* coords, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int x = idx % width;
    const int y = idx / width;

    if (x >= width || y >= height) return; // Bounds check

    char half_x = static_cast<char>(x * 0.5f); // Approximate half coordinate
    char half_y = static_cast<char>(y * 0.5f); // Approximate half coordinate

    coords[idx] = half_x;
    coords[width * height + idx + 1] = half_y; // Store in second half of array, out-of-bounds write
}
