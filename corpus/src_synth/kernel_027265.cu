// task: Perform 2D Inverse Haar Wavelet Transform using shared memory for row/column filtering (float)
// injection_type: divergent_thread

// args:   input: Input array in global memory, output: Output array in global memory, width: Width of the image, height: Height of the image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width / blockDim.x) * (height / blockDim.y), blockDim.x = blockDim.y = warpSize

#include <cuda_runtime.h>

__device__ float inverse_haar(float a, float b) {
    return 0.5f * (a + b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Load data into shared memory
    __shared__ float s_data[32][32];
    s_data[threadIdx.y][threadIdx.x] = input[y * width + x];

    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    int idx = threadIdx.y * blockDim.x + threadIdx.x;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            s_data[threadIdx.y][threadIdx.x] += s_data[threadIdx.y][threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write back to global memory
    output[y * width + x] = s_data[threadIdx.y][threadIdx.x];
}
