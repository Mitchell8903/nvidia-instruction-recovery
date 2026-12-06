// task: 2D Lifting Scheme DWT update step (Haar, float, row-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of floats, size is width*height
// bounds: input dimensions must be powers of 2
// launch: 1D grid with blockDim.x = width / 2, gridDim.x = height

__device__ float computeHaarUpdate(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x >= width || y >= height) return;

    // Bounds check for shared memory access
    extern __shared__ float sdata[];
    int idx = threadIdx.x;
    if (idx < width / 2) {
        sdata[idx] = input[y * width + x];
        sdata[idx + width / 2] = computeHaarUpdate(sdata[idx], sdata[idx + 1]);
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Write back the updated values
    if (idx < width / 2) {
        input[y * width + x] = sdata[idx];
    }
}
