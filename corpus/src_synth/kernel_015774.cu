// task: Apply a `float` 3x3 horizontal median filter to 2D wind speed.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        output[y * width + x] = input[y * width + x];
        return;
    }

    __shared__ float shared[9];

    int idx = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            shared[idx++] = input[(y + i) * width + (x + j)];
        }
    }

    __syncthreads();

    if (threadIdx.x < 5) { // Introduce barrier divergence
        float sorted[9];
        for (int i = 0; i < 9; ++i) {
            sorted[i] = shared[i];
        }

        for (int i = 1; i < 9; ++i) {
            if (sorted[i] < sorted[i - 1]) {
                float temp = sorted[i];
                sorted[i] = sorted[i - 1];
                sorted[i - 1] = temp;
            }
        }

        output[y * width + x] = sorted[4];
    }
}
