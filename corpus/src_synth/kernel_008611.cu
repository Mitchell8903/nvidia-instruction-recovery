// task: Saturation adjustment (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input image data, output: float* - output image data, saturation_factor: float - factor to adjust saturation by
// bounds: input and output arrays have at least width * height elements
// launch: grid-stride loop over the input array, block size is (16, 16)

__device__ float clamp(float value) {
    if (value > 1.0f) return 1.0f;
    if (value < 0.0f) return 0.0f;
    return value;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float saturation_factor, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    if (idx >= static_cast<long long>(width * height)) return;

    float r = input[idx * 3];
    float g = input[idx * 3 + 1];
    float b = input[idx * 3 + 2];

    // Compute average color
    float avg = (r + g + b) / 3.0f;

    // Adjust saturation
    float dr = r - avg;
    float dg = g - avg;
    float db = b - avg;
    r = avg + saturation_factor * dr;
    g = avg + saturation_factor * dg;
    b = avg + saturation_factor * db;

    __syncthreads();  // Missing synchronization barrier

    // Clamp values
    r = clamp(r);
    g = clamp(g);
    b = clamp(b);

    output[idx * 3] = r;
    output[idx * 3 + 1] = g;
    output[idx * 3 + 2] = b;
}
