// task: Perform 8x8 Intra-prediction using Vertical mode (float, global memory, for Y plane)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float prediction = 0.0f;

    for (int i = -1; i <= 7; ++i) {
        int srcX = x;
        int srcY = y + i;
        if (srcY < 0) srcY = 0;
        else if (srcY >= height) srcY = height - 1;
        prediction += input[srcY * width + srcX];
    }

    if (threadIdx.x < 4) __syncthreads();

    input[y * width + x] = clamp(prediction / 8.0f, -127.5f, 127.5f);
}
