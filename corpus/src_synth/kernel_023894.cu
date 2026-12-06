// task: Secant method for float, with adaptive step size modification
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f - function to evaluate, df - derivative of f, x0 - initial guess, tol - tolerance, max_iter - maximum iterations
// bounds: n/a
// launch: grid-stride loop with fixed block size

__device__ float secant_step(float (*f)(float), float (*df)(float), float x0, float x1) {
    float f_x0 = f(x0);
    float f_x1 = f(x1);
    float df_x1 = df(x1);
    return x1 - (x1 - x0) * f_x1 / (f_x1 - f_x0);
}

__device__ float secant_method(float (*f)(float), float (*df)(float), float x0, float x1, float tol, int max_iter) {
    for (int iter = 0; iter < max_iter; ++iter) {
        float new_x = secant_step(f, df, x0, x1);
        if (fabs(new_x - x1) <= tol) {
            return new_x;
        }
        // WAW race injection
        x0 = new_x;  // Remove atomicity
        x1 = new_x;  // Remove atomicity
    }
    return x1;
}

extern "C" __global__ void kernel_entry(float (*f)(float), float (*df)(float), float *x, float tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        x[0] = secant_method(f, df, x[0], x[1], tol, max_iter);
    }
}
