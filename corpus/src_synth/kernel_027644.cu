// task: Generate prediction from intra mode 5 (diagonal down-right, 8x8 block)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: input data pointer, width: image width, height: image height, stride: pitch of src_data
// bounds: src_data points to valid memory, 0 <= x < width, 0 <= y < height, width and height are multiples of 8
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8, gridDim.y = (height + 7) / 8, blockDim.y = 8

__device__ float calculatePrediction(float a, float b, float c, float d) {
    return (a + b + c + d) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* src_data, int width, int height, int stride) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;

    if (x > 0 && y < height - 1) {
        a = src_data[(y + 1) * stride + x - 1];
    }
    if (y < height - 1) {
        b = src_data[(y + 1) * stride + x];
    }
    if (x < width - 1 && y < height - 1) {
        c = src_data[(y + 1) * stride + x + 1];
    }

    float prediction = calculatePrediction(a, b, c, d);

    // Store result back to global memory (if needed)
    // src_data[y * stride + x] = prediction;
}
