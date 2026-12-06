// task: SGM path aggregation (float, vertical T->B, P1/P2 from constant memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T: tile height, B: block height, P1: constant pointer to precomputed values 1, P2: constant pointer to precomputed values 2
// bounds: T must be a multiple of blockDim.y; gridDim.y must match the number of tiles
// launch: gridDim.x * blockDim.x = number of tiles
extern "C" __global__ void kernel_entry(float* output, const float* P1, const float* P2, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; y += blockDim.y) {
        int tile_y = y / blockDim.y;
        int tile_y_b = tile_y * blockDim.y;

        float p1_val = P1[x * height + y];
        float p2_val = P2[x * height + y];

        for (int ty = 0; ty < blockDim.y; ++ty) {
            int global_y = tile_y_b + ty;
            if (global_y >= height) continue;

            output[x * height + global_y] = p1_val + p2_val; // OUT-OF-BOUNDS WRITE: global_y should be less than or equal to height - 1
        }
    }
}
