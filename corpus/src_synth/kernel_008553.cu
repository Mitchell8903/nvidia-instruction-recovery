// task: Grayscale Gaussian blur 3x3 (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int x = idx + i;
                int y = idy + j;
                if (x >= 0 && x < width && y >= 0 && y < height) {
                    sum += input[y * width + x] * gaussian(i) * gaussian(j);
                }
            }
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

        output[idy * width + idx] = static_cast<char>(sum / (9.0f));
    }
}
