// task: Romberg Integration (first Richardson step) for float semicircle top half (sqrt(1-x^2)) with per-block partial sums to global memory with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0 - starting x value, step - step size, n - number of points, result - output array for partial sums
// bounds: x0 + (n-1)*step <= 1.0
// launch: grid stride loop, each block processes a segment of the integral

__device__ float rombergStep(float x0, int idx) {
    return (x0 + idx * blockDim.x * blockDim.y / 2.0f) < 1.0f ? sqrt(1.0f - (x0 + idx * blockDim.x * blockDim.y / 2.0f) * (x0 + idx * blockDim.x * blockDim.y / 2.0f)) : 0.0f;
}

extern "C" __global__ void kernel_entry(float* result, float x0, float step, int n) {
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int bid = blockIdx.x;
    const long long i = static_cast<long long>(tid + bid * blockDim.x * blockDim.y);
    
    if (i < static_cast<long long>(n)) {
        float sum = 0.0f;
        for (int j = 0; j < blockDim.x * blockDim.y / 2; ++j) {
            sum += rombergStep(x0, i + j);
        }
        result[bid] += step * sum;
    }

    if (tid % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
}
