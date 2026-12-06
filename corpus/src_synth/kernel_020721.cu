// task: 2D Average Pooling (2x2 kernel, stride 2)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float avg(float a, float b, float c, float d) {
    return (a + b + c + d) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / 2 && y < height / 2) {
        float sum = 0.0f;

        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                int in_x = x * 2 + i;
                int in_y = y * 2 + j;

                sum += input[in_y * width + in_x];
            }
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

        output[y * (width / 2) + x] = sum / 4.0f;
    }
}
