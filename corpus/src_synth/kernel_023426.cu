// task: Trapezoidal Rule for double Lorentzian function (1/(1+x^2)) with global atomic sum with loop unrolling
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double lorentzian(double x) {
    return 1.0 / (1.0 + x * x);
}

extern "C" __global__ void kernel_entry(int n, double a, double b, double *output) {
    const int stride = blockDim.x * gridDim.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    double h = (b - a) / n;
    double sum = 0.5 * (lorentzian(a + i * h) + lorentzian(a + (i + 1) * h));

    for (int j = 2; j < stride && i + j < n; j += stride) {
        sum += lorentzian(a + (i + j) * h);
    }

    __shared__ double shared_sum[32];
    int tid = threadIdx.x % 32;
    shared_sum[tid] = sum;

    // Removed __syncthreads() here to introduce WAR
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
    }

    if (tid == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
