// task: Z-stack deconvolution (float, Richardson-Lucy algorithm)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float gaussian_kernel(float x, float sigma) {
    return exp(-(x * x) / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* kernel,
    float* output,
    int width,
    int height,
    int depth,
    float lambda
) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    output[z * width * height + y * width + x] = 0.0f;

    for (int k = -1; k <= 1; ++k) {
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                const long long nx = x + i;
                const long long ny = y + j;
                const long long nz = z + k;

                if (nx >= width || ny >= height || nz >= depth) continue;

                float kernel_value = kernel[(k + 1) * 9 + (j + 1) * 3 + (i + 1)];
                // Replace atomicAdd with a non-atomic write
                output[z * width * height + y * width + x] += input[nz * width * height + ny * width + nx] * kernel_value;
            }
        }
    }

    __syncthreads();

    for (int k = -2; k <= 2; ++k) {
        for (int j = -2; j <= 2; ++j) {
            for (int i = -2; i <= 2; ++i) {
                const long long nx = x + i;
                const long long ny = y + j;
                const long long nz = z + k;

                if (nx >= width || ny >= height || nz >= depth) continue;

                float kernel_value = gaussian_kernel((i + j + k) / 2.0f, lambda);
                // Remove the if (threadIdx.x == 0) guard
                output[z * width * height + y * width + x] += input[nz * width * height + ny * width + nx] * kernel_value;
            }
        }
    }

    __syncthreads();
}
