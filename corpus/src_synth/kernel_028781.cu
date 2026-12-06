// task: Raster N x N Gaussian blur (double, separable, texture memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: N x N input image (double), output: N x N output image (double)
// bounds: 0 <= x, y < N
// launch: min(32, ceil(N / blockDim.x)) in both x and y dimensions

extern "C" __global__ void kernel_entry(double *input, double *output, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;

    double sum = 0.0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < N && ny >= 0 && ny < N) {
                sum += input[ny * N + nx];
            }
        }
    }

    // Injected vulnerability: missing __syncthreads() before read
    output[y * N + x] = sum / 9.0;
}
