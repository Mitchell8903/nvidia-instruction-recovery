// task: 2D SWT level 1 decomposition (Haar, float, column-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input image data of size width x height
// bounds: width and height must be powers of 2
// launch: grid.x = width / 2, grid.y = height, block.x = 2, block.y = 1

__device__ float haar(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_diff(float a, float b) {
    return (a - b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long i = blockIdx.y * blockDim.y + threadIdx.y;
    const long long j = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    if (i < height && j < width - 1) {
        const float a = input[i * width + j];
        const float b = input[i * width + j + 1];

        if (threadIdx.x == 0) {
            __syncthreads();
        }

        output[i * width + j] = haar(a, b);
        output[i * width + j + 1] = haar_diff(a, b);
    }
}
