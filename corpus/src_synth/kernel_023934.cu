// task: False Position for double, with a mechanism to detect and escape oscillations
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0: initial guess 1, x1: initial guess 2, f: function pointer, tol: tolerance, max_iter: maximum iterations
// bounds: x0 and x1 must bracket a root (f(x0) * f(x1) < 0), tol > 0, max_iter > 0
// launch: Any grid/block size, assumes sufficient memory on device for shared variables

extern "C" __global__ void kernel_entry(double* x0, double* x1, double* f, double* tol, int* max_iter, double* result) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx >= 1) return; // Only one thread needs to perform the operation
    
    __shared__ double fx0, fx1;
    fx0 = f[0];
    fx1 = f[1];
    
    double x2 = (*x1 - *x0) * fx0 / (fx1 - fx0);
    int iter = 0;
    
    while ((abs(x2 - *x0) > *tol) && (iter < *max_iter)) {
        if ((f[2] * f[3]) < 0) { // Check for oscillation
            x2 = (*x1 + *x0) / 2.0; // Bisection method to escape oscillations
        }
        
        fx0 = f[0];
        fx1 = f[1];
        double fx2 = f[2];
        
        if (fx0 * fx2 < 0) {
            *x1 = x2;
            // Removed the atomic write guard
            fx1 = fx2; // WAW data race here
        } else {
            *x0 = x2;
            // Removed the atomic write guard
            fx0 = fx2; // WAW data race here
        }
        
        x2 = (*x1 - *x0) * fx0 / (fx1 - fx0);
        iter++;
    }
    
    result[0] = x2;
}
