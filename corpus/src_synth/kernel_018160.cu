// task: Compute Sobel X gradient (int32, global memory, for larger dynamic range)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* input,
    int* output,
    int width,
    int height) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    const int* row = &input[y * width];
    const int left = row[x - 1];
    const int right = row[x + 1];

    output[y * width + x + 1] = (right - left); // Out-of-bounds write
}
