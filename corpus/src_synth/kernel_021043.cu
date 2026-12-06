// task: Downsample 2D observation map using average pooling (float, half)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data, output: output data, width: input width, height: input height, poolSize: size of pooling window, stride: stride of pooling
// bounds: 0 <= x < width, 0 <= y < height, 0 <= dx < poolSize, 0 <= dy < poolSize, 0 <= sx < stride, 0 <= sy < stride
// launch: gridDim.x = (width + stride - 1) / stride, gridDim.y = (height + stride - 1) / stride, blockDim.x = min(poolSize, width), blockDim.y = min(poolSize, height)

__device__ float averagePooling(float* input, int width, int height, int x, int y, int poolSize, int stride) {
    float sum = 0.0f;
    int count = 0;
    for (int dx = 0; dx < poolSize && (x + dx) < width; ++dx) {
        for (int dy = 0; dy < poolSize && (y + dy) < height; ++dy) {
            sum += input[(y + dy) * width + x + dx];
            count++;
        }
    }
    return sum / count;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int poolSize, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width / stride + x] = averagePooling(input, width, height, x * stride, y * stride, poolSize, stride);
    }
}
