// task: Apply steerable filter (e.g., first-order Gaussian derivative) for float image
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float gaussianDerivative(float x, float sigma) {
    return -x * exp(-0.5 * pow(x / sigma, 2)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int w, int h, float sigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int i = -w/2; i <= w/2; ++i) {
        for (int j = -h/2; j <= h/2; ++j) {
            int idxIn = (y + j) * w + (x + i);
            sum += in[idxIn] * gaussianDerivative(i, sigma); // Removed __syncthreads()
        }
    }

    out[y * w + x] = sum;
}
