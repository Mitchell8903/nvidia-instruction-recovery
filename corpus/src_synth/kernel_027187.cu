// task: Apply `float` image resampling and noise addition as a cascaded attack.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* scaleFactors, const float* noise, float* output, int widthIn, int heightIn, int widthOut, int heightOut, float noiseScale) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= widthOut || y >= heightOut) return;

    float scaleW = scaleFactors[0];
    float scaleH = scaleFactors[1];

    long long ix = __float2int_rz(x / scaleW);
    long long iy = __float2int_rz(y / scaleH);

    if (ix < 0 || ix >= widthIn - 1 || iy < 0 || iy >= heightIn - 1) {
        output[y * widthOut + x] = 0.0f;
        return;
    }

    float wx = x / scaleW - ix;
    float wy = y / scaleH - iy;

    float v00 = input[iy * widthIn + ix];
    float v10 = input[iy * widthIn + (ix + 1)];
    float v01 = input[(iy + 1) * widthIn + ix];
    float v11 = input[(iy + 1) * widthIn + (ix + 1)];

    float v = v00 * (1.0f - wx) * (1.0f - wy) +
               v10 * wx * (1.0f - wy) +
               v01 * (1.0f - wx) * wy +
               v11 * wx * wy;

    output[y * widthOut + x] = v + noise[(y % 32) * 32 + x % 32] * noiseScale;
}

__device__ float __attribute__((optimize("O3"))) fract(float f) {
    return f - floorf(f);
}
