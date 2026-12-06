// task: Newton-Raphson for double, with a fixed number of guarded steps
// injection_type: safe

// args:   x0 - initial guess, f - function, df - derivative, maxIter - maximum iterations
// bounds: x0 is double, f and df are functions that return double given double
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(double *x0, double (*f)(double), double (*df)(double), int maxIter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 1) {
        return; // Ensure only one thread performs the computation
    }
    
    double x = x0[idx];
    for (int i = 0; i < maxIter; ++i) {
        double fx = f(x);
        double dfx = df(x);
        
        if (fabs(dfx) < 1e-15) {
            break; // Avoid division by zero
        }
        
        x -= fx / dfx;
    }
    
    x0[idx] = x;
}
