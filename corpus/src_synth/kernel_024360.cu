// task: Bilinear 2D image interpolation (float) with explicit global memory caching (L2 hint)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float v1, float v2, float t) {
    return v1 + (v2 - v1) * t;
}

extern "C" __global__ void kernel_entry(float* srcImage, int width, int height, float* outImage, float x, float y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float u = x / width;
    float v = y / height;
    float fu = floorf(u);
    float fv = floorf(v);
    float du = u - fu;
    float dv = v - fv;

    int ix1 = __float2int_ru(fu);
    int ix2 = ix1 + 1;
    int iy1 = __float2int_ru(fv);
    int iy2 = iy1 + 1;

    if (ix1 < 0) ix1 = 0; if (ix1 >= width - 1) ix1 = width - 2;
    if (iy1 < 0) iy1 = 0; if (iy1 >= height - 1) iy1 = height - 2;

    float v11 = srcImage[iy1 * width + ix1];
    float v12 = srcImage[iy2 * width + ix1]; // Read before write
    float v21 = srcImage[iy1 * width + ix2];
    float v22 = srcImage[iy2 * width + ix2];

    __syncthreads(); // Missing sync barrier

    float v1 = interpolate(v11, v12, dv);
    float v2 = interpolate(v21, v22, dv);

    outImage[idx] = interpolate(v1, v2, du);
}
