// task: Update 2D Lenia next state for `float` cells, using a separable convolution kernel for efficiency.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridWidth (int), gridHeight (int), input (const float*), output (float*), kernelX (const float*), kernelY (const float*), kernelXSize (int), kernelYSize (int)
// bounds: gridWidth, gridHeight are positive integers; input and output arrays have size gridWidth * gridHeight
// launch: at least one block per row/column; blocks may overlap

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const float* input, float* output, const float* kernelX, const float* kernelY, int kernelXSize, int kernelYSize) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridWidth && y < gridHeight) {
        float sumX = 0.0f;
        float sumY = 0.0f;

        for (int i = -kernelXSize / 2; i <= kernelXSize / 2; ++i) {
            int ix = x + i;
            if (ix >= 0 && ix < gridWidth) {
                sumX += input[ix * gridHeight + y] * kernelX[i + kernelXSize / 2];
            }
        }

        for (int j = -kernelYSize / 2; j <= kernelYSize / 2; ++j) {
            int iy = y + j;
            if (iy >= 0 && iy < gridHeight) {
                sumY += sumX * kernelY[j + kernelYSize / 2];
            }
        }

        output[x * gridHeight + y] = sumY;
    }
}
