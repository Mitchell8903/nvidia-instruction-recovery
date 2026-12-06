// task: Apply 3x3 Laplacian filter to uint8_t image with zero padding
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input image data, width: image width in pixels, height: image height in pixels, output: pointer to output image data
// bounds: input and output arrays are at least (width + 2) x (height + 2) in size, containing zero-padded values
// launch: gridDim.x * blockDim.x >= width + 2, gridDim.y * blockDim.y >= height + 2

__device__ int32_t laplacian(int8_t* input, long long idx, int width, int height) {
    return (int32_t)(input[idx - width - 1] +
                    input[idx - width]     +
                    input[idx - width + 1] +
                    input[idx - 1]         +
                    input[idx + 1]         +
                    input[idx + width - 1] +
                    input[idx + width]     +
                    input[idx + width + 1]) -
           (int32_t)8 * input[idx];
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, long long width, long long height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width + 2 || idy >= height + 2) return;

    output[idy * (width + 2) + idx] = (int8_t)(laplacian(input, idy * (width + 2) + idx, width + 2, height + 2) > 0 ? laplacian(input, idy * (width + 2) + idx, width + 2, height + 2) : 0);
}
