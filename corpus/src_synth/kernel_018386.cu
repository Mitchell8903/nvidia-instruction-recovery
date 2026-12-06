// task: Average pooling, 2x2 kernel, stride 2, half
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: input image width, height: input image height, output: output image data
// bounds: width and height are multiples of 2, input and output arrays are large enough to hold the results
// launch: gridDim.x = (width + 1) / 2, gridDim.y = (height + 1) / 2, blockDim.x = blockDim.y = 1

__device__ float avg(float a, float b, float c, float d) {
    return (a + b + c + d) * 0.25f;
}

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output) {
    const int x = blockIdx.x * 2 + threadIdx.x;
    const int y = blockIdx.y * 2 + threadIdx.y;

    if (x < width && y < height) {
        const int idx1 = y * width + x;
        const int idx2 = (y + 1) * width + x;
        const int idx3 = y * width + (x + 1);
        const int idx4 = (y + 1) * width + (x + 1);

        // Missing __syncthreads() here
        output[idx1] = avg(input[idx1], input[idx2], input[idx3], input[idx4]);
    }
}
