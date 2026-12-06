// task: 2D inverse Haar DWT for LH reconstruction (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float haar_dec(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_inc(float a, float b) {
    return (b - a) * 0.5f;
}

extern "C" __global__ void kernel_entry(
    float* in,
    float* out,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        float a = in[idx];
        float b = in[idx + width];

        out[idx] = a;  // Non-atomic write
        out[idx + width] = b;  // Non-atomic write
    }
}
