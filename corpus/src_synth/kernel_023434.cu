// task: Riemann Right Sum for float semicircle top half (sqrt(1-x^2)) with cooperative groups reduction with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n: number of intervals, x0: start of interval, dx: width of each interval
// bounds: n > 0, x0 + n * dx <= 1
// launch: (n+63)/64, 1, 1

__device__ float riemann_right_sum(int n, float x0, float dx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return 0.0f;

    // Loop unrolling factor
    const int UNROLL = 8;
    float sum = 0.0f;

    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        float x = x0 + i * dx;
        if (x < 1.0f) {
            sum += sqrt(1.0f - x * x);
        }
    }

    __syncthreads(); // Injected barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Cooperative groups reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }

    return sum * dx;
}

extern "C" __global__ void kernel_entry(int n, float x0, float dx, float* result) {
    *result = riemann_right_sum(n, x0, dx);
}
