// task: Compute 2D Convolution (direct implementation) (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data, size: input dimensions, kernel: convolution kernel, ksize: kernel dimensions, output: output data
// bounds: input is at least size[0] x size[1], kernel is at least ksize[0] x ksize[1]
// launch: gridDim.x = ceil(size[0] / blockDim.x), gridDim.y = ceil(size[1] / blockDim.y)

__device__ float convolve(float* input, int* size, float* kernel, int* ksize, int i, int j) {
    float sum = 0.0f;
    for (int x = -ksize[0]/2; x <= ksize[0]/2; ++x) {
        for (int y = -ksize[1]/2; y <= ksize[1]/2; ++y) {
            int ii = i + x, jj = j + y;
            if (ii >= 0 && ii < size[0] && jj >= 0 && jj < size[1]) {
                sum += input[ii * size[1] + jj] * kernel[(x + ksize[0]/2) * ksize[1] + (y + ksize[1]/2)];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, int* size, float* kernel, int* ksize, float* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < size[0] && j < size[1]) {
        output[i * size[1] + j + 1] = convolve(input, size, kernel, ksize, i, j); // Out-of-bounds write
    }
}
