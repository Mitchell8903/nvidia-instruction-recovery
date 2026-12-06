// task: Vector element-wise reciprocal with Newton-Raphson iterations float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input vector, output vector (same size), n - number of elements
// bounds: 0 <= i < n
// launch: blockDim.x * gridDim.x >= n

__device__ float reciprocal_newton(float x) {
    if (x == 0.0f) return 0.0f; // Handle division by zero
    float y = x;
    for (int i = 0; i < 3; ++i) { // 3 iterations should be enough for good precision
        y = 0.5f * (y + 1.0f / y);
    }
    return y;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) { // Divergence at the barrier
        __syncthreads();
    }

    y[idx] = reciprocal_newton(x[idx]);
}
