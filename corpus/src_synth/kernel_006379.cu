// task: Compute local material properties from a texture map (float, bilinear interpolation of material parameters)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u float - normalized u coordinate [0, 1]
//         v float - normalized v coordinate [0, 1]
// bounds: texture dimensions are power of two and known at compile time
// launch: one thread per pixel in the texture

__device__ float interpolate(float tl, float tr, float bl, float br, float u, float v) {
    return (1.0f - u) * ((1.0f - v) * tl + v * bl) + u * ((1.0f - v) * tr + v * br);
}

extern "C" __global__ void kernel_entry(float* output, const float* texture, int width, int height, float u, float v) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int tu = static_cast<int>(u * width);
        int tv = static_cast<int>(v * height);

        // Bounds check
        if (tu >= width - 1 || tv >= height - 1) return;

        float tl = texture[tv * width + tu];
        float tr = texture[tv * width + tu + 1];
        float bl = texture[(tv + 1) * width + tu];
        float br = texture[(tv + 1) * width + tu + 1];

        // OOB write vulnerability
        output[idx + 1] = interpolate(tl, tr, bl, br, u - static_cast<float>(tu), v - static_cast<float>(tv));
    }
}
