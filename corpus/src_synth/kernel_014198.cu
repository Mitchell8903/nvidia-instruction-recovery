// task: 2D inverse Haar DWT column-wise on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data, output: output data, width: width of the image, height: height of the image
// bounds: width and height are positive integers
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

__device__ float haarDownsample(float x0, float x1) {
    return (x0 - x1) * 0.70710678f; // sqrt(2)/2
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        for (int k = 0; k <= width - col; k += blockDim.x) { // out-of-bounds write
            float x0 = input[(long long)row * width + (col + k)];
            float x1 = input[(long long)row * width + (col + k + 1)];

            output[(long long)row * width + (col + k)] = haarDownsample(x0, x1);
        }
    }

    __syncthreads();
}
