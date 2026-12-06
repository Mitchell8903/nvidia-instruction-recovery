// task: Fuse 2D DWT level 1 and `float` watermark embedding into LL sub-band.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float embed_watermark(float value, float watermark) {
    return value * (1.0f - watermark);
}

extern "C" __global__ void kernel_entry(float* in_dwt, float* watermarks, float* out_ll, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * static_cast<long long>(width) + x;

    out_ll[idx] = embed_watermark(in_dwt[idx], watermarks[idx]); // OOB READ here
}
