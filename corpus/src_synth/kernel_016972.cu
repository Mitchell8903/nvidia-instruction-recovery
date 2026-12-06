// task: Determine 2D Wireworld next state, outputting state to a `uchar4` RGBA texture.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gridDim.x, blockDim.x, gridDim.y, blockDim.y, inputTexture, outputTexture, width, height
// bounds: width and height are positive integers
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(dim3 gridDim, dim3 blockDim, uchar4* inputTexture, uchar4* outputTexture, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int idx = y * width + x;
    uchar4 cell = inputTexture[idx];

    int neighborCount = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                uchar4 neighbor = inputTexture[ny * width + nx];
                if (neighbor.x == 1 || neighbor.y == 1 || neighbor.z == 1) {
                    ++neighborCount;
                }
            }
        }
    }

    // Removed __syncthreads() here
    unsigned char newState;
    switch (cell.x) {
        case 0: newState = (neighborCount == 2); break;
        case 1: newState = (neighborCount == 1); break;
        default: newState = cell.x; break;
    }

    outputTexture[idx].x = newState; // Write phase
    outputTexture[idx].y = 0;
    outputTexture[idx].z = 0;
    outputTexture[idx].w = 0;

    __syncthreads(); // Added back here
}
