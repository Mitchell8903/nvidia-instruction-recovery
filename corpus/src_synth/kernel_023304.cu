// task: Simpson's 3/8 Rule for double x squared (x^2) with per-block partial sums to global memory with vector loads
// injection_type: safe

#include <cuda_runtime.h>

__device__ double simpsons_rule(double a, double b, int n) {
    if (n < 1) return 0.0;
    double h = (b - a) / n;
    double sum = (a * a + b * b) / 3.0;
    for (int i = 1; i < n; ++i) {
        double x = a + i * h;
        sum += ((i % 3 == 1) ? 3 : 2) * (x * x);
    }
    return sum * h / 8.0;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long partial_sum = 0;
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        partial_sum += simpsons_rule(input[i], input[i + 1], 1);
    }

    __shared__ double shared_partial[256];
    int tid = threadIdx.x;
    shared_partial[tid] = partial_sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_partial[tid] += shared_partial[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, shared_partial[0]);
    }
}
