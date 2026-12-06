// task: Directional Sobel filter (e.g., 90 degrees) `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output image data, width: Image width, height: Image height
// bounds: width > 1, height > 1
// launch: GridDim.x * blockDim.x >= width - 2, GridDim.y * blockDim.y >= height - 2

__device__ float sobel_filter(float input[3]) {
    return -input[0] + input[2];
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x >= width - 1 || y >= height - 1) return;

    __shared__ float s_input[3];
    s_input[0] = input[(y - 1) * width + x - 1];
    s_input[1] = input[y * width + x];
    s_input[2] = input[(y + 1) * width + x];

    __syncthreads();

    float sobel_result = sobel_filter(s_input);
    output[y * width + x] = sobel_result; // WAW race: multiple threads can write to the same address
}
