// task: Monte Carlo 2D integration with stratified uniform sampling for floats.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x1, x2, y1, y2 - bounds of the integration domain
// bounds: 0 <= x1 < x2, 0 <= y1 < y2
// launch: grid stride loop over [x1, x2) and [y1, y2)
extern "C" __global__ void kernel_entry(float* result, const float x1, const float x2, const float y1, const float y2) {
    long long x_index = blockIdx.x * blockDim.x + threadIdx.x;
    long long y_index = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_index >= static_cast<long long>(x2 - x1) || y_index >= static_cast<long long>(y2 - y1)) {
        return;
    }

    float x = x1 + (x_index + 0.5f) / static_cast<float>(blockDim.x * gridDim.x);
    float y = y1 + (y_index + 0.5f) / static_cast<float>(blockDim.y * gridDim.y);

    // Function to integrate: f(x, y) = x^2 + y^2
    float integrand = x * x + y * y;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    atomicAdd(result, integrand);
}
