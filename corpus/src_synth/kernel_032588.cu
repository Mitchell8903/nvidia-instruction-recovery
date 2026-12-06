// task: Edge detection (int8, Sobel operator, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* inputImage, int8_t* outputImage, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    int sumGx = 0, sumGy = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = idx + j;
            const int ny = idy + i;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            sumGx += gx[i + 1][j + 1] * inputImage[ny * width + nx];
            sumGy += gy[i + 1][j + 1] * inputImage[ny * width + nx];
        }
    }

    const int magnitude = abs(sumGx) + abs(sumGy);
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
    outputImage[idy * width + idx] = static_cast<int8_t>(magnitude > 255 ? 255 : magnitude);
}
