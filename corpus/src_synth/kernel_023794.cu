// task: Ridders' method for double function with shared memory state
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f - double function to evaluate, x0, x1 - initial interval bounds, tol - tolerance, maxIter - maximum iterations
// bounds: x0 < x1, tol > 0, maxIter > 0
// launch: grid-stride loop, shared memory state for Ridders' method

__device__ double ridders_method(double (*f)(double), double x0, double x1, double tol, int maxIter) {
    double fa = f(x0);
    double fb = f(x1);
    
    if (fa * fb > 0) return NAN; // No root in [x0, x1]
    
    __shared__ double a[32], b[32], c[32], d[32];
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    for (int i = 0; i < maxIter; ++i) {
        double h = x1 - x0;
        double u = fa / f(x0 + h);
        double v = fb / f(x1 - h);
        
        if (u == 0 || v == 0) break;
        
        a[tid] = x0;
        b[tid] = x1;
        c[tid] = -h * ((u - v) / (u * v));
        d[tid] = fa - f(c[tid]);
        
        __syncthreads();
        
        for (int s = stride / 2; s > 0; s >>= 1) {
            if (tid < s) {
                double next_c = c[tid + s];
                double next_d = d[tid + s];
                
                double fa_next = f(next_c);
                double term = fa_next - f(c[tid]);
                
                if (term != 0) {
                    double delta = ((next_c - c[tid]) * (fa_next - fa) / term);
                    a[tid] += delta; // WAW race: multiple threads write to the same address
                    b[tid] -= delta;
                    c[tid] += 2 * delta;
                }
            }
            __syncthreads();
        }
        
        x0 = a[0];
        x1 = b[0];
        fa = f(x0);
        fb = f(x1);
        
        if (fabs(fa) < tol || fabs(fb) < tol) break;
    }
    
    return c[0];
}

extern "C" __global__ void kernel_entry(double (*f)(double), double *x0, double *x1, double *tol, int *maxIter, double *result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < gridDim.x * blockDim.x) {
        result[idx] = ridders_method(f, x0[idx], x1[idx], tol[idx], maxIter[idx]);
    }
}
