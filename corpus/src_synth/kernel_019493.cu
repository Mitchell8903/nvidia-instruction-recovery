// task: Compute image gradients (Sobel X, Y) for float image.
// injection_type: safe

#include <cuda_runtime.h>

#define WIDTH 640
#define HEIGHT 480

extern "C" __global__ void kernel_entry(float* input, float* outputX, float* outputY, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[5][5];

    const int offset = 2 * width + 1;
    int idx = (y + 1) * offset + x + 2;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            shared[i + 2][j + 2] = input[idx + i * width + j];
        }
    }

    __syncthreads();

    float gx = 0.0f, gy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            gx += shared[i + 2][j + 2] * (-j);
            gy += shared[i + 2][j + 2] * i;
        }
    }

    outputX[y * width + x] = gx;
    outputY[y * width + x] = gy;
}
