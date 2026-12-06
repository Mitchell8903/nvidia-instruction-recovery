// task: Apply 3x3 anisotropic diffusion using Mean Curvature flow step for float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height, float dt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    const long long idx = y * width + x;

    float dx2 = input[idx + width] - 2 * input[idx] + input[idx - width];
    float dy2 = input[idx + 1] - 2 * input[idx] + input[idx - 1];

    float laplacian = dx2 + dy2;
    float mean_curvature = (dx2 * dy2) / (pow(dx2, 2) + pow(dy2, 2));

    output[idx] = input[idx] + dt * mean_curvature * laplacian; // WAW data race here

    __syncthreads();
}
