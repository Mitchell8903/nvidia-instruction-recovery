// task: Fused windowed sum of (IxIt, IyIt) (float, 3x3 window, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dot_product(float a[3], float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

extern "C" __global__ void kernel_entry(float *I, int Iw, int Ih, float *IxIt, float *IyIt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= Iw || y >= Ih) return;

    __shared__ float shared_I[3][3];
    __syncthreads();

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int ix = x + dx;
            int iy = y + dy;

            if (ix >= Iw || iy >= Ih) continue;

            shared_I[1 + dx][1 + dy] = I[iy * Iw + ix];
        }
    }

    __syncthreads();

    float sum_x = 0.0f;
    float sum_y = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        sum_x += dot_product(shared_I[i + 1], shared_I[2]); // OOB READ here
        sum_y += dot_product(shared_I[2], shared_I[i + 1]);
    }

    IxIt[y * Iw + x] = sum_x;
    IyIt[y * Iw + x] = sum_y;
}
