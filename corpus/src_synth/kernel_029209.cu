// task: Fuse multiple point cloud attribute channels into a single packed `uint` (e.g., `rgb + intensity`)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ uint packRGBIntensity(float r, float g, float b, float intensity) {
    unsigned char red = __float2uint_rn(r * 255.0f);
    unsigned char green = __float2uint_rn(g * 255.0f);
    unsigned char blue = __float2uint_rn(b * 255.0f);
    unsigned char alpha = __float2uint_rn(intensity * 255.0f);
    return (alpha << 24) | (blue << 16) | (green << 8) | red;
}

extern "C" __global__ void kernel_entry(float* rgb, float* intensity, uint* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n) { // Out-of-bounds write: change < to <=
        output[index] = packRGBIntensity(rgb[index * 3], rgb[index * 3 + 1], rgb[index * 3 + 2], intensity[index]);
    }
}
