// task: Steffensen's method for double polynomial, checking for convergence using multiple criteria
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define MAX_ITER 100

__device__ double steffensen_poly(double x) {
    return x * x * x - 2 * x + 2;
}

__device__ double steffensen_jacobi(double x) {
    return 3 * x * x - 2;
}

extern "C" __global__ void kernel_entry(double* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        double xi = x[idx];
        for (int iter = 0; iter < MAX_ITER; ++iter) {
            double fxi = steffensen_poly(xi);
            double jfxi = steffensen_jacobi(xi);

            if (fabs(jfxi) < 1e-12) break;
            xi -= fxi / jfxi;

            // Check for convergence
            if (fabs(xi - x[idx]) < 1e-8 || fabs(fxi) < 1e-8) {
                x[idx] = xi;
                break;
            }
        }
    }

    __syncthreads();  // Divergent barrier: only some threads reach this point
}
