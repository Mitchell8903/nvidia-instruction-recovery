// task: Windowed sum of IyIt product (float, 3x3 window)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float product(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* Iy, float* It, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -1; i <= 2; ++i) { // Change upper bound from 1 to 2
            for (int j = -1; j <= 2; ++j) {
                int ix = x + i;
                int iy = y + j;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += product(Iy[iy * width + ix], It[iy * width + ix]);
                }
            }
        }
        output[y * width + x] = sum;
    }
}
