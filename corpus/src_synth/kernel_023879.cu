// task: Batched Newton-Raphson for double, outputting number of iterations to converge
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0 - initial guess array (double*), n - number of elements (int), tolerance - convergence tolerance (double)
// bounds: x0 is at least n doubles, tolerance > 0
// launch: blockDim.x should divide n evenly

__device__ double f(double x) {
    return sin(x) - cos(x);
}

__device__ double df(double x) {
    return cos(x) + sin(x);
}

extern "C" __global__ void kernel_entry(double* x0, int* iterations, int n, double tolerance) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double x = x0[idx];
    int iter = 0;

    while (true) {
        // Move __syncthreads() before the read phase
        __syncthreads();
        double fx = f(x);
        double dfx = df(x);
        double dx = -fx / dfx;

        // Update x
        x += dx;
        if (abs(dx) < tolerance) break;

        iter++;
    }

    iterations[idx] = iter;
}
