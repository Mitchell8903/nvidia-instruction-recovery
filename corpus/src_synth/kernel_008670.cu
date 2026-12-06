// task: De-Bayering (RGGB to RGB, bilinear interpolation, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input RGGB bayer image in float
//         output: pointer to output RGB image in float
// bounds: input width and height are multiples of 2
// launch: grid size (input.height / 2, input.width / 2), block size (1, 1)
extern "C" __global__ void kernel_entry(float* input, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int width = gridDim.x * blockDim.x;
    int height = gridDim.y * blockDim.y;

    if (x >= width / 2 || y >= height / 2) return;

    __shared__ float s_input[4];

    long long idx = ((long long)y * width + x) * 4;

    // Load neighboring pixels
    s_input[0] = input[idx];
    s_input[1] = input[idx + 4];
    s_input[2] = input[idx + width * 4];
    s_input[3] = input[idx + width * 4 + 4];

    __syncthreads();

    // Bilinear interpolation
    float r = (s_input[0] + s_input[1]) / 2.0f;
    float g = (s_input[0] + s_input[2]) / 2.0f;
    float b = (s_input[3] + s_input[1]) / 2.0f;

    long long out_idx = ((long long)y * width + x) * 3;
    output[out_idx] = r;
    output[out_idx + 1] = g;
    output[out_idx + 2] = b;
}
