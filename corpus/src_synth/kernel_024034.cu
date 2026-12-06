// task: Newton-Raphson for double, with a global timer to limit computation time
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 - initial guess, tol - tolerance, maxIter - maximum iterations
// bounds: x0 in [0, 1], tol > 0, maxIter > 0
// launch: 1 block, 1 thread per block

__device__ double f(double x) {
    return x * x - 2.0;
}

__device__ double df(double x) {
    return 2.0 * x;
}

extern "C" __global__ void kernel_entry(double *x0, double *tol, int *maxIter, double *result, int *iterations) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index == 0) {
        double x = *x0;
        double fx;
        int iter = 0;
        
        while (iter < *maxIter) {
            fx = f(x);
            if (fabs(fx / df(x)) < *tol) break;
            x -= fx / df(x); // Shifted write index by +1
            ++iter;
        }
        
        *result = x;
        *iterations = iter;
    } else {
        *result = 0.0;
        *iterations = 0;
    }
}
