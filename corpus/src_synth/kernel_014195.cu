// task: 2D forward Haar DWT row-wise on float data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    for (int col = blockIdx.x * blockDim.x; col < width; col += blockDim.x * gridDim.x) {
        int idx = row * width + col;
        float a = input[idx];
        float b = input[idx + 1];

        output[idx] = (a + b) / 2.0f;

        if (threadIdx.x == 0) { __syncthreads(); }

        output[idx + 1] = (b - a) / 2.0f;
    }
}
