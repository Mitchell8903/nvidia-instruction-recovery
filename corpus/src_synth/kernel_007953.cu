// task: Apply 3x3 Gaussian blur to double-precision float image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input image data, width: image width, height: image height, output: output image data
// bounds: width > 0, height > 0
// launch: grid stride loop over rows, block size of at least 1x3

__device__ double gaussian(double x) {
    return (1.0 / (2 * M_PI)) * exp(-0.5 * x * x);
}

extern "C" __global__ void kernel_entry(const double* img, int width, int height, double* output) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width - 2) return; // bounds check for grid-stride loop

    __shared__ double shared[3];
    shared[threadIdx.x] = img[(row * width) + col];
    shared[threadIdx.x + 1] = img[(row * width) + col + 1];
    shared[threadIdx.x + 2] = img[(row * width) + col + 2];

    __syncthreads();

    double sum = gaussian(-(col - (width / 2))) * shared[0] +
                 gaussian(-(col - (width / 2) + 1)) * shared[1] +
                 gaussian(-(col - (width / 2) + 2)) * shared[2];

    output[(row * width) + col + 1] = sum; // out-of-bounds write
}
