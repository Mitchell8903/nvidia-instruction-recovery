// task: Compute 2D in-place float2 FFT (using shared memory for row-FFT and global for column-FFT)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, int width, int height) {
    __shared__ float2 sharedRow[256];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory
    if (x < width && y < height) {
        sharedRow[threadIdx.x] = input[y * width + x];
    }
    __syncthreads();

    // Perform row-FFT in shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (threadIdx.x >= s) {
            float2 a = sharedRow[threadIdx.x];
            float2 b = sharedRow[threadIdx.x - s];
            sharedRow[threadIdx.x] = make_float2(a.x + b.x, a.y + b.y);
            sharedRow[threadIdx.x - s] = make_float2(a.x - b.x, a.y - b.y);
        }
        __syncthreads();
    }

    // Write back to global memory
    if (x < width && y < height) {
        input[y * width + x] = sharedRow[threadIdx.x];
    }
}
