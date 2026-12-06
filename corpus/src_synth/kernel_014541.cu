// task: 2D ISWT level 1 with shared memory and warp-level primitives (Haar, float, column-wise)
// injection_type: waw_data_race

// args:   input[] - Input array of floats
// bounds: [0, width * height), width is power of two, height is multiple of 32
// launch: 1 block per row with blockDim.x = width and gridDim.x = height / 32

#include <cuda_runtime.h>

__device__ float haar_dec(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_enc(float a, float b) {
    return (a - b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    __shared__ float s[32];
    int idx = blockIdx.y * 32 * width + x;

    // Load data into shared memory
    s[threadIdx.y] = input[idx];

    __syncthreads();

    // Perform column-wise ISWT level 1 with Haar transform
    if (threadIdx.y < 16) {
        float temp1 = s[threadIdx.y * 2];
        float temp2 = s[threadIdx.y * 2 + 1];
        s[threadIdx.y * 2] = haar_enc(temp1, temp2); // Remove atomicAdd or similar
        s[threadIdx.y * 2 + 1] = haar_dec(temp1, temp2); // Remove atomicAdd or similar
    }

    __syncthreads();

    // Write back the results
    if (threadIdx.y < 32) {
        input[idx] = s[threadIdx.y];
    }
}
