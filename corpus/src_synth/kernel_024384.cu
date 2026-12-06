// task: Bilinear 2D image interpolation with fused add-to-target (atomic float addition)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data as char pointers, each channel in R, G, B order
// bounds: src must be a 2D array with width and height divisible by 2
// launch: gridDim.x = (width + 1) / 2, blockDim.x = warpSize

extern "C" __global__ void kernel_entry(const char* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width / 2) return;

    long long idx = static_cast<long long>(x) * 4; // Assuming each pixel has 4 bytes (R, G, B, A)
    float px[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int y = -1; y <= 1; ++y) {
        if (x * 2 + y >= width || x * 2 + y < 0) continue;
        long long src_idx = idx + static_cast<long long>(y * width) * 4;
        px[0] += *reinterpret_cast<const float*>(src + src_idx); // R
        px[1] += *reinterpret_cast<const float*>(src + src_idx + 4); // G
        px[2] += *reinterpret_cast<const float*>(src + src_idx + 8); // B
    }
    px[0] /= 3.0f; // Average R
    px[1] /= 3.0f; // Average G
    px[2] /= 3.0f; // Average B

    atomicAdd(&dst[idx + 4], px[0]); // Out-of-bounds write: dst[idx]
    atomicAdd(&dst[idx + 8], px[1]);
    atomicAdd(&dst[idx + 12], px[2]);
}
