// task: Check if a set of 2D points forms a line (float, collinearity test)
// injection_type: safe

// args:   x1, y1, x2, y2 - coordinates of first point
// bounds: none
// launch: 2D grid-stride loop

#include <cuda_runtime.h>

__device__ float cross_product(float x1, float y1, float x2, float y2) {
    return x1 * y2 - y1 * x2;
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, int width, int height, char* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int row = idx / width;
        int col = idx % width;

        float px1 = x[row * width + col];
        float py1 = y[row * width + col];

        float px2 = x[(row - 1 + height) % height * width + (col - 1 + width) % width];
        float py2 = y[(row - 1 + height) % height * width + (col - 1 + width) % width];

        float cp = cross_product(px1, py1, px2, py2);
        if (cp == 0.0f) {
            result[idx] = 1;
        } else {
            result[idx] = 0;
        }
    }
}
