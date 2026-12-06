// task: Detect Voronoi boundary pixels in a given site ID map (int).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* site_id_map, int width, int height, int* boundary_pixels) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    if ((x == 0 || x == width - 1) || (y == 0 || y == height - 1)) {
        boundary_pixels[idx] = 1;
    } else {
        boundary_pixels[idx] = 0;
    }
}
