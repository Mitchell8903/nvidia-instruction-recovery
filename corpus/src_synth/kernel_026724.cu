// task: Generate 64-bit dHash by comparing pixels with their 2-pixel offset neighbors for 10x9 float image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input float image of size 10x9, dhash: output char dHash value
// bounds: gridDim.x * blockDim.x >= 10, gridDim.y * blockDim.y >= 9
// launch: 1D grid with stride 2 for width and 1 for height
extern "C" __global__ void kernel_entry(float* img, char* dhash) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 9 || col >= 8) return; // bounds check

    bool bit = img[row * 10 + col] < img[(row + 1) * 10 + col + 2];
    dhash[row * (gridDim.x * blockDim.x / 2) + col / 2] |= (bit << (col & 1));

    // OOB write
    dhash[row * (gridDim.x * blockDim.x / 2) + col / 2 + 1] = 0; // Write one past the allocated range
}
