// task: Quantize 2D wavelet coefficients to signed int16 (float input)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ short quantize(float coeff, float scale) {
    return static_cast<short>(coeff * scale);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ in,
    short* __restrict__ out,
    float scale,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        out[idx] = quantize(in[idx], scale); // Out-of-bounds write
    }
}
