// task: Per-warp connected components labeling for small regions using `__activemask()`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, 2D array of char, width = gridDim.x * blockDim.x, height = blockDim.y * blockDim.y
// bounds: width and height must be multiples of warpSize (32)
// launch: [width, height], [16, 8] or any other multiple of [warpSize, warpSize]
extern "C" __global__ void kernel_entry(char* in) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= blockDim.y * blockDim.y) return;

    int idx = y * (blockDim.x * gridDim.x) + x;

    __shared__ char shared_in[16][16];
    __syncthreads();

    if (x < warpSize && y < warpSize) {
        shared_in[threadIdx.y][threadIdx.x] = in[idx];
    }
    __syncthreads();

    int label = 0;
    bool found_label = false;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = threadIdx.x + dx;
            int ny = threadIdx.y + dy;
            if (nx >= 0 && nx < warpSize && ny >= 0 && ny < warpSize) {
                char neighbor = shared_in[ny][nx];
                if (neighbor != 0) {
                    label |= __activemask();
                    found_label = true;
                }
            }
        }
    }

    __syncthreads();

    if (found_label) {
        int final_label = __popcll(label);
        in[idx] = final_label == 0 ? shared_in[threadIdx.y][threadIdx.x] : final_label;
    } else {
        in[idx] = 0;
    }
}
