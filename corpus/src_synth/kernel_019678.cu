// task: Apply histogram equalization (uint8, texture memory).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image data, output: pointer to output image data, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: grid size (width/256, height), block size (256, 1)

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    const unsigned char pixel = input[idx];

    // Histogram calculation and equalization
    __shared__ int histogram[256];
    if (threadIdx.x < 256) {
        histogram[threadIdx.x] = 0;
    }
    __syncthreads();

    atomicAdd(&histogram[pixel], 1);
    // Removed the second syncthreads()

    // Cumulative distribution function
    for (int i = 1; i < 256; ++i) {
        histogram[i] += histogram[i - 1];
    }
    __syncthreads();

    // Normalize and write output
    const unsigned char normalizedPixel = static_cast<unsigned char>((histogram[pixel] * 255.0f) / (width * height));
    output[idx] = normalizedPixel;
}
