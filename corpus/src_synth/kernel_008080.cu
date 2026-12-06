// task: Apply 9x9 Gaussian blur to float image using shared memory tiling
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: pointer to input image data, output_image: pointer to output image data, width: image width, height: image height, shared_size: size of shared memory in bytes
// bounds: input_image is a 2D array with dimensions [width][height], output_image has the same dimensions, width and height are positive integers, shared_size is at least 9*9*sizeof(float)
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x) {
    return expf(-(x * x));
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height, char* shared_memory) {
    extern __shared__ float s_data[];

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int index = y * width + x;
    s_data[threadIdx.y * blockDim.x + threadIdx.x] = input_image[index];
    __syncthreads();

    float sum = 0.0f;
    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            long long sx = x + i;
            long long sy = y + j;

            if (sx < 0 || sx >= width || sy < 0 || sy >= height) continue;

            float dx = abs(i);
            float dy = abs(j);
            float weight = gaussian(dx) * gaussian(dy);
            sum += s_data[(sy - y + 4) * blockDim.x + sx - x + 5] * weight; // oob read
        }
    }

    output_image[index] = sum / (9.0f * 9.0f);
}
