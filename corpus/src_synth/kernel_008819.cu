// task: Apply color matrix (3x3 float matrix, RGB)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, const float *matrix, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;

        for (int i = 0; i < 3; ++i) {
            r += input[(y * width + x) * 3 + i] * matrix[i];
            g += input[(y * width + x) * 3 + i + 3] * matrix[i + 3];
            b += input[(y * width + x) * 3 + i + 6] * matrix[i + 6];
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[(y * width + x) * 3] = r;
        output[(y * width + x) * 3 + 1] = g;
        output[(y * width + x) * 3 + 2] = b;
    }
}
