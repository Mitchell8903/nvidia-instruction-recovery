// task: Compute 2D batched R2C float FFT with dynamic image dimensions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: complex input data in device memory, output: real output data in device memory, width: width of the images, height: height of the images, batch: number of images in the batch
// bounds: width and height are positive integers, batch is a positive integer
// launch: grid size (batch, 1), block size (height, width)
extern "C" __global__ void kernel_entry(float2* input, float* output, int width, int height, int batch) {
    const long long idx = blockIdx.x * blockDim.y + threadIdx.y;
    const long long idy = blockIdx.y * blockDim.x + threadIdx.x;

    if (idx < batch && idy < height && threadIdx.x < width) {
        const long long linear_idx = idx * height * width + idy * width + threadIdx.x;
        output[linear_idx] = input[linear_idx].x * input[linear_idx].x + input[linear_idx].y * input[linear_idx].y; // WAW race here
    }
}
