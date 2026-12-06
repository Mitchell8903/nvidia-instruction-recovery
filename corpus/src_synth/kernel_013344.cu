// task: Convert grayscale image to RGB (float to float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input grayscale image (float)
//         output: pointer to output RGB image (float3)
// bounds: width and height are positive integers
// launch: grid stride loop, each thread processes one pixel

extern "C" __global__ void kernel_entry(float* input, float3* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    const float gray = input[index];

    output[index].x = gray;
    output[index].y = gray;
    output[index].z = gray;
}
