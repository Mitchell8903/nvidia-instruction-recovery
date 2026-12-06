// task: Newton-Raphson for double, with a global atomic counter for total iterations across all problems
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* input, int* count
// bounds: input is a pointer to an array of doubles; count is a pointer to a single integer
// launch: grid-stride loop, each thread processes one element of the input array

__device__ double f(double x) {
    return x * x - 2.0;
}

__device__ double df(double x) {
    return 2.0 * x;
}

extern "C" __global__ void kernel_entry(double* input, int* count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    double x = input[index];
    int iterations = 0;
    const double tolerance = 1e-10;
    while (f(x) > tolerance) {
        x -= f(x) / df(x);
        iterations++;
    }

    // Injected WAW data race
    *count = iterations; // Replaced atomicAdd with non-atomic write

    __syncthreads();
}
