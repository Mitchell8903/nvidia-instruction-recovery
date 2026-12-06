// task: Newton-Raphson for double, with an adaptive derivative calculation precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0: initial guess, tol: tolerance, max_iter: maximum iterations
// bounds: x0 in [-1.5, 1.5], tol > 0, max_iter > 0
// launch: grid-stride loop over x0 with shared memory for tolerance and iteration count

__device__ double f(double x) {
    return x * x - 2.0;
}

__device__ double df(double x) {
    return 2.0 * x;
}

extern "C" __global__ void kernel_entry(double* x0, double* result, long long n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= n) return;

    double x = x0[tid];
    double tol = 1.0e-6;
    int max_iter = 100;

    __shared__ double shared_tol[256];
    __shared__ int shared_max_iter[256];

    if (threadIdx.x < 256) {
        shared_tol[threadIdx.x] = tol;
        shared_max_iter[threadIdx.x] = max_iter;
    }

    // Removed __syncthreads() here
    for (int i = 0; i < shared_max_iter[threadIdx.x]; ++i) {
        double fx = f(x);
        if (fabs(fx) < shared_tol[threadIdx.x]) break;

        double dfx = df(x);
        x -= fx / dfx;
    }

    // Moved __syncthreads() here
    __syncthreads();

    result[tid] = x;
}
