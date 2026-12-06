// task: ACEScg to sRGB conversion (float, RRT+ODT approximation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input float array, output float array, size of the arrays
// bounds: input size must be divisible by 256
// launch: gridDim.x * blockDim.x must be at least input_size

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float r = input[idx * 3];
    float g = input[idx * 3 + 1];
    float b = input[idx * 3 + 2];

    // Apply RRT approximation
    r = pow(r, 0.454545f);
    g = pow(g, 0.454545f);
    b = pow(b, 0.454545f);

    // Apply ODT transformation
    if (r <= 0.0031308f) r *= 12.92f;
    else r = 1.055f * pow(r, 1.0f / 2.4f) - 0.055f;

    if (g <= 0.0031308f) g *= 12.92f;
    else g = 1.055f * pow(g, 1.0f / 2.4f) - 0.055f;

    if (b <= 0.0031308f) b *= 12.92f;
    else b = 1.055f * pow(b, 1.0f / 2.4f) - 0.055f;

    // Inject WAW data race
    output[idx * 3] = threadIdx.x % 2 == 0 ? r : g; // Multiple threads write to the same address
    output[idx * 3 + 1] = threadIdx.x % 2 == 0 ? g : b;
    output[idx * 3 + 2] = threadIdx.x % 2 == 0 ? b : r;
}
