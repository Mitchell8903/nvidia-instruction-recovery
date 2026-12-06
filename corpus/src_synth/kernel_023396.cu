// task: Trapezoidal Rule for float natural logarithm (log(x)) with per-block partial sums to global memory with vector loads
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float log_trapezoidal_rule(float a, float b, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return 0.0f;

    float h = (b - a) / n;
    float x = a + idx * h;
    float y = log(x);

    if (idx == 0) {
        return (h / 2) * (y + log(a + (n-1) * h));
    } else if (idx == n-1) {
        return (h / 2) * (log(b) + y);
    } else {
        return h * y;
    }
}

extern "C" __global__ void kernel_entry(float a, float b, int n, float* x) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float result = log_trapezoidal_rule(a, b, n); // Removed __syncthreads()
    x[idx] = result; // Race condition here
}
