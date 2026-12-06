// task: Quantize 4x4 DWT coefficients (float, dead-zone quantizer)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in[out] float* h_out, int width, int height, int stride, float threshold
// bounds: width and height must be powers of 2
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ __forceinline__ float dead_zone_quantize(float value, float threshold) {
    if (value > threshold) return value;
    if (value < -threshold) return value;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* h_out, int width, int height, int stride, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * stride + x;
        h_out[index] = dead_zone_quantize(h_out[index], threshold); // Removed atomicAdd
    }
}
