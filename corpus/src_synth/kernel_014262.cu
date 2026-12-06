// task: 2D forward Haar DWT for HH subband computation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, width: width of the input image, height: height of the input image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width / 2) / blockDim.x, gridDim.y = (height / 2) / blockDim.y

__device__ float average(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float difference(float a, float b) {
    return (a - b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    int idx_in = y * width + x;
    int idx_out = (y / 2) * (width / 2) + (x / 2);

    float a = input[idx_in];
    float b = input[idx_in + width];

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx_out] = average(a, b);
}
