// task: Ridders' method for double function, outputting convergence status
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - function to evaluate, x1 - initial guess 1, x2 - initial guess 2, tol - tolerance for convergence
// bounds: x1 and x2 must be such that f(x1) * f(x2) < 0
// launch: min(32, blockDim.x), 1

extern "C" __global__ void kernel_entry(float (*f)(float), float* x1, float* x2, float* tol, int* status) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        float f_x1 = f(x1[0]);
        float f_x2 = f(x2[0]);
        if (f_x1 * f_x2 >= 0.0f) {
            status[0] = -1; // Invalid interval
            return;
        }
        
        int iter = 0;
        while (iter < 100) { // Maximum iterations
            float d = 0.667f * (*x2 - *x1);
            float x3 = *x1 + d;
            float f_x3 = f(x3);
            
            if (f_x3 == 0.0f) {
                break;
            }
            
            float h = (f_x2 - f_x1) / f_x3;
            float x4 = x3 - h;
            float f_x4 = f(x4);
            
            if (f_x4 == 0.0f) {
                break;
            }
            
            *x2 = x3 + (x3 - x4) * ((f_x3 - f_x1) / (f_x3 - f_x4)); // OOB write here
            f_x2 = f(*x2);
            
            if (fabs(f_x2) < *tol) {
                status[0] = 1; // Converged
                break;
            }
            
            *x1 = x4;
            f_x1 = f(x4);
            
            ++iter;
        }
        
        if (iter == 100) {
            status[0] = -2; // Maximum iterations reached without convergence
        }
    }
}
