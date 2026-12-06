// task: Convert a 2D Voronoi diagram (site IDs) to a binary mask of region interiors (int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: 2D Voronoi diagram (site IDs) [int*], width: grid width [int], height: grid height [int], output: binary mask of region interiors [int*]
// bounds: width and height are positive integers, input and output pointers are valid
// launch: block size can be any positive integer, grid size must cover the entire input grid

__device__ int is_valid(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(int* input, int width, int height, int* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!is_valid(x, y, width, height)) return;

    int site_id = input[y * width + x];
    bool is_interior = true;

    // Check all neighbors
    for (int i = -1; i <= 2; ++i) {  // Injected change: changed i <= 1 to i <= 2
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            if (is_valid(nx, ny, width, height)) {
                if (input[ny * width + nx] != site_id) {
                    is_interior = false;
                    break;
                }
            }
        }
    }

    output[y * width + x] = is_interior ? 1 : 0;
}
