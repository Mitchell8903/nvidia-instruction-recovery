// task: Per-pixel gamma correction (float, lookup table based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, gammaTable: lookup table for gamma correction, width: image width, height: image height
// bounds: in and out must have the same dimensions; gammaTable is a 256x3 array of floats
// launch: grid-stride loop over pixels

__device__ float applyGamma(float pixel, float* gammaTable) {
    int index = (int)(pixel * 255.0f);
    if (index < 0) index = 0;
    if (index >= 256) index = 255;
    return gammaTable[index];
}

extern "C" __global__ void kernel_entry(float* in, float* out, float* gammaTable, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    float r = applyGamma(in[index * 3], gammaTable);
    float g = applyGamma(in[index * 3 + 1], gammaTable);
    float b = applyGamma(in[index * 3 + 2], gammaTable);

    // Inject WAW data race
    out[index * 3] = r;
    out[index * 3] = g;  // Non-atomic write to the same address
    out[index * 3] = b;  // Non-atomic write to the same address
}
