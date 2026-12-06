// task: Sample texture-based emission light source (float).
// injection_type: oob_read

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float clamp(float v, float minv, float maxv) {
    return v < minv ? minv : (v > maxv ? maxv : v);
}

extern "C" __global__ void kernel_entry(
    const float * __restrict__ texture_data,
    float * __restrict__ output,
    int width, int height,
    float scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * static_cast<long long>(width) + x;
    output[index] = scale * texture_data[index + 1]; // OOB read
}
