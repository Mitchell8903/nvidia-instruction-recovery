// task: Secant method for complex double function
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double f(double x) {
    return sin(x) - cos(x);
}

__device__ double df(double x) {
    return cos(x) + sin(x);
}

extern "C" __global__ void kernel_entry(char* args, char* bounds, char* launch) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = ((long long*)bounds)[0];
    double a = ((double*)args)[0];
    double b = ((double*)args)[1];

    if (i >= n) return;

    __shared__ double shared_a, shared_b;
    if (threadIdx.x == 0) {
        shared_a = a + i * (b - a) / n;
        shared_b = f(shared_a);
    }
    __syncthreads();

    for (int j = 0; j < 100; ++j) {
        double c = shared_a - shared_b * (shared_a - shared_b) / df(shared_a);
        if (fabs(c - shared_a) < 1e-6) break;
        shared_a = c;
    // WAW race introduced here
    shared_b = f(shared_a);  // Original: atomicAdd(&shared_b, f(shared_a));
    }

    ((double*)args)[i] = shared_a;
}
