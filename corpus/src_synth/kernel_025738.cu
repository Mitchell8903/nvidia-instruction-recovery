// task: Generate normal floats (mu, sigma) for each element of a 2D grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mu_out, float* sigma_out, const int width, const int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const long long idx = static_cast<long long>(y) * width + x;

    if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence

    mu_out[idx] = __sinf(static_cast<float>(idx));
    sigma_out[idx] = __cosf(static_cast<float>(idx));
}
