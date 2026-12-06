// task: Compute motion compensated residual (I1(x,y) - I2(x+u, y+v), half)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_residual(float *I1, float *I2, int x, int y, int u, int v, int width, int height) {
    int idx1 = (y * width + x);
    int idx2 = ((y + v) * width + (x + u));

    if (idx1 >= 0 && idx1 < width * height && idx2 >= 0 && idx2 < width * height) {
        return (I1[idx1] - I2[idx2]) / 2.0f;
    } else {
        return 0.0f; // Clamp out-of-bounds values
    }
}

extern "C" __global__ void kernel_entry(float *I1, float *I2, float *residual, int width, int height, int u, int v) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        residual[y * width + x] = compute_residual(I1, I2, x, y, u, v, width, height);
    }
}
