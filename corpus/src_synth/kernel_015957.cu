// task: Apply 9-point stencil for 2D explicit diffusion of pollutants (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input data grid, dst: output data grid, width: grid width, height: grid height, dt: time step, diff_coeff: diffusion coefficient
// bounds: width > 1, height > 1
// launch: (width / blockDim.x + 1) * (height / blockDim.y + 1), (blockDim.x, blockDim.y)
extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, float dt, float diff_coeff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        const long long idx = y * static_cast<long long>(width) + x;
        float sum = src[idx];
        __syncthreads(); // Missing barrier
        sum += diff_coeff * (src[idx - width] + src[idx + width] - 2.0f * src[idx]);
        sum += diff_coeff * (src[idx - 1] + src[idx + 1] - 2.0f * src[idx]);
        dst[idx] = sum * dt;
    }
}
