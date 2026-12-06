// task: Inverse Distance Weighting 2D interpolation (p=3, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    double sum_weight = 0.0;
    double sum_value = 0.0;

    for (int j = -2; j <= 2; ++j) {
        for (int i = -2; i <= 2; ++i) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            double distance_squared = i * i + j * j;
            double weight = 1.0 / (distance_squared == 0 ? 1.0 : pow(distance_squared, 3));

            sum_weight += weight;
            sum_value += in[ny * width + nx] * weight;
        }
    }

    if (threadIdx.x < blockDim.x - 1) __syncthreads(); // Introduce barrier divergence

    out[y * width + x] = sum_value / sum_weight;
}
