// task: Generate an axis label texture (RGBA uint8)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   width: int - image width in pixels
// bounds: width > 0
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(int width, unsigned char* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    // RGBA values for a simple gradient
    float r = static_cast<float>(x) / (width - 1);
    float g = 0.5f * (1 - cos(r * 2 * M_PI));
    float b = 0.5f * (1 + cos(r * 2 * M_PI));
    float a = 1.0f;

    output[4 * x] = static_cast<unsigned char>(r * 255);
    output[4 * x + 1] = static_cast<unsigned char>(g * 255); // Removed __syncthreads()
    output[4 * x + 2] = static_cast<unsigned char>(b * 255);
    output[4 * x + 3] = static_cast<unsigned char>(a * 255);

    // __threadfence(); // Removed for potential race condition
}
