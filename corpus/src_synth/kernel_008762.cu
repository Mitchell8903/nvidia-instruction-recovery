// task: Grayscale image moments computation (float, second order)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inData - input grayscale image data (float)
// bounds: inWidth and inHeight are positive integers
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float* outMoment, const float* inData, int inWidth, int inHeight) {
    __shared__ float shared[16][16];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for global memory access
    if (x < inWidth && y < inHeight) {
        // Load data into shared memory
        shared[threadIdx.y][threadIdx.x] = inData[y * inWidth + x];
    }

    __syncthreads();

    float sumX = 0.0f, sumY = 0.0f, sumXY = 0.0f;

    // Bounds check for shared memory access
    if (threadIdx.y < 16 && threadIdx.x < 16) {
        float val = shared[threadIdx.y][threadIdx.x];
        sumX += val * threadIdx.x;
        sumY += val * threadIdx.y;
        sumXY += val * threadIdx.x * threadIdx.y;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Reduce across threads in the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sumX += __shfl_xor_sync(0xFFFFFFFF, sumX, s);
            sumY += __shfl_xor_sync(0xFFFFFFFF, sumY, s);
            sumXY += __shfl_xor_sync(0xFFFFFFFF, sumXY, s);
        }
    }

    // Block 0 writes to global memory
    if (threadIdx.x == 0) {
        outMoment[blockIdx.y * gridDim.x + blockIdx.x] = sumX * sumY / sumXY;
    }
}
