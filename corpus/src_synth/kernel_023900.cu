// task: Steffensen's method for double, with warm-up iterations
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0 [initial guess], tol [convergence tolerance], max_iter [maximum number of iterations]
// bounds: x0 is a double, tol is a double, max_iter is an int
// launch: grid-stride loop with dynamic shared memory per block

__device__ double steffensen(double f(double), double x0) {
    double fx = f(x0);
    double fx2 = f(fx);
    return x0 - (fx2 * fx) / ((fx2 - 2.0 * fx + x0) * fx);
}

extern "C" __global__ void kernel_entry(double* out, double (*f)(double), double x0, double tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) return; // Warm-up iteration

    __shared__ double shared_x[256];
    shared_x[threadIdx.x] = x0;
    __syncthreads();

    for (int iter = 0; iter < max_iter; ++iter) {
        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= 1) {
            double current_x = shared_x[tid - 1];
            double fx = f(current_x);
            double fx2 = f(fx);
            double next_x = current_x - (fx2 * fx) / ((fx2 - 2.0 * fx + current_x) * fx);

            if (fabs(next_x - current_x) < tol) {
                shared_x[tid] = next_x;
                __syncthreads();
                break;
            }

            shared_x[tid] = next_x;
        }
    }

    __syncthreads();
    out[idx] = shared_x[threadIdx.x];
}
