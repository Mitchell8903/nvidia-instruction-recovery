// task: False Position for float, storing function values in thread-local storage
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0 - initial guess
//        x1 - second initial guess
//        func - pointer to the function that returns f(x)
//        tol - tolerance for convergence
// bounds: x0, x1 must be in valid range for func, tol > 0
// launch: grid-stride loop, block size 32

extern "C" __global__ void kernel_entry(float* x0, float* x1, float (*func)(float), float tol) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float f0, f1;
    // Removed __syncthreads() here to introduce race condition

    f0 = func(x0[idx]);
    f1 = func(x1[idx]);

    while (abs(f0 - f1) > tol && abs(f0) > tol && abs(f1) > tol) {
        __syncthreads();

        float x_new = x0[idx] - f0 * (x1[idx] - x0[idx]) / (f1 - f0);
        float f_new = func(x_new);

        if (f_new == 0.0f || abs(f_new) < tol) {
            break;
        }

        if (f0 * f_new < 0) {
            f1 = f_new;
            x1[idx] = x_new;
        } else {
            f0 = f_new;
            x0[idx] = x_new;
        }
    }

    __syncthreads();
    x0[idx] = x0[idx];
    x1[idx] = x1[idx];
}
