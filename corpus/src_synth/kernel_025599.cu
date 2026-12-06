// task: Pad a tensor with zeros (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float get_value(float* data, int width, int height, int depth, long long x, long long y, long long z) {
    if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
        return data[z * width * height + y * width + x];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth, int pad_width, int pad_height, int pad_depth) {
    long long linear_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long x = (linear_idx % (width + 2 * pad_width)) - pad_width;
    long long y = ((linear_idx / (width + 2 * pad_width)) % (height + 2 * pad_height)) - pad_height;
    long long z = (linear_idx / ((width + 2 * pad_width) * (height + 2 * pad_height)));

    output[z * (width + 2 * pad_width) * (height + 2 * pad_height) + y * (width + 2 * pad_width) + x] = get_value(input, width, height, depth, x, y, z);
}
