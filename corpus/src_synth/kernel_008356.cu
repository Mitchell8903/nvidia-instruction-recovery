// task: 3x3 Min filter (grayscale erosion) `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to the input grayscale image, width: width of the input image, height: height of the input image, output: pointer to the output grayscale image
// bounds: width and height are positive integers, input and output images have dimensions width x height
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float min3x3(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    return min(min(a, b), min(c, min(d, min(e, min(f, min(g, min(h, i)))))));
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    output[y * width + x] = min3x3(
        input[(y - 1) * width + (x - 1)], input[(y - 1) * width + x], input[(y - 1) * width + (x + 1)],
        input[y * width + (x - 1)], input[y * width + x], input[y * width + (x + 1)],
        input[(y + 1) * width + (x - 1)], input[(y + 1) * width + x], input[(y + 1) * width + (x + 1)]
    );
}
