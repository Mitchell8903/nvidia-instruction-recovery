// task: Windowed sum of IxIy product (float, 3x3 window, shared memory tiling)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input array, IxIy pairs (float), width: Width of the input array
// bounds: width is a multiple of 32, gridDim.x * blockDim.x covers the entire width
// launch: 1D launch with gridDim.x and blockDim.x set to cover the width

__device__ float product(float x, float y) {
    return x * y;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x;

    if (idx >= width) return;

    __shared__ float shared[3][3];

    // Load data into shared memory
    for (int i = 0; i < 3; ++i) {
        if (idx + i * stride >= width) continue;
        shared[threadIdx.y][i] = input[(idx + i * stride) * 2];
        shared[threadIdx.y][i + 1] = input[(idx + i * stride) * 2 + 1];
    }
    __syncthreads();

    // Compute windowed sum of product
    float sum = 0.0f;
    if (threadIdx.y < 3) {
        for (int j = 0; j < 3; ++j) {
            sum += product(shared[j][threadIdx.x], shared[j][threadIdx.x + 1]);
        }
    }

    output[idx] = sum;
}
