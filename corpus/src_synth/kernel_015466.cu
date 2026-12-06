// task: Apply 5-point stencil for `float` 2D Laplacian operator with periodic boundary conditions.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, width: image width, height: image height
// bounds: width and height must be at least 3 to avoid out-of-bounds accesses
// launch: grid size (width/3, height/3), block size (3, 3)
extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum = 0.0f;

    // Apply 5-point stencil with periodic boundary conditions
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = (x + j + width) % width;
            int ny = (y + i + height) % height;
            sum += src[ny * width + nx];
        }
    }

    // Apply Laplacian stencil
    dst[idx + 1] = (sum - 4.0f * src[idx]) / 8.0f; // oob_write vulnerability
}
