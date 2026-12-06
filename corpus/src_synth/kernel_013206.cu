// task: RGBA image compositing (A over B blend) (float4)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rgba_a: input image A (char4), rgba_b: input image B (char4)
// bounds: images are of the same size and accessible by global memory
// launch: [gridDim.x, gridDim.y] matches image dimensions, blockDim.x = blockDim.y = 16

extern "C" __global__ void kernel_entry(char4* rgba_a, char4* rgba_b) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x || y >= gridDim.y) return;

    // Bounds check
    if (x < 0 || x >= static_cast<long long>(gridDim.x) ||
        y < 0 || y >= static_cast<long long>(gridDim.y)) {
        return;
    }

    // Load pixels from global memory
    char4 pixel_a = rgba_a[y * gridDim.x + x];
    char4 pixel_b = rgba_b[y * gridDim.x + x];

    // Convert to float for blending
    float fa[4] = {static_cast<float>(pixel_a.x) / 255.0f, static_cast<float>(pixel_a.y) / 255.0f,
                   static_cast<float>(pixel_a.z) / 255.0f, static_cast<float>(pixel_a.w) / 255.0f};
    float fb[4] = {static_cast<float>(pixel_b.x) / 255.0f, static_cast<float>(pixel_b.y) / 255.0f,
                   static_cast<float>(pixel_b.z) / 255.0f, static_cast<float>(pixel_b.w) / 255.0f};

    // Blend using alpha compositing formula (A over B blend)
    float fo[4];
    for (int i = 0; i < 4; ++i) {
        if (fa[i] + fb[i] > 1.0f) {
            fo[i] = 255.0f;
        } else {
            fo[i] = fa[i] / (1.0f - fb[i]);
        }
    }

    // Clamp to valid range
    for (int i = 0; i < 4; ++i) {
        if (fo[i] > 255.0f) fo[i] = 255.0f;
        else if (fo[i] < 0.0f) fo[i] = 0.0f;
    }

    // Convert back to char
    pixel_a.x = static_cast<char>(fo[0]);
    pixel_a.y = static_cast<char>(fo[1]);
    pixel_a.z = static_cast<char>(fo[2]);
    pixel_a.w = static_cast<char>(fo[3]);

    // Store the result in global memory
    if (threadIdx.x < blockDim.x) {
        rgba_a[y * gridDim.x + x] = pixel_a;
    }
}
