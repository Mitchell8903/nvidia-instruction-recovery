// task: Secant method for float function, storing last two points in thread-local registers
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0: initial guess 1, x1: initial guess 2, f: function to evaluate
// bounds: x0 and x1 are valid for the entire execution; f(x) is defined on the domain of [x0, x1]
// launch: grid-stride loop over thread indices; x0 and x1 are shared across threads

extern "C" __global__ void kernel_entry(float *x0, float *x1, float *f, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float f_x0 = f[idx];
        float f_x1 = f[idx];

        for (int i = 0; i < 50; ++i) { // Maximum 50 iterations
            float x2 = x1[idx] - f_x1 * (x1[idx] - x0[idx]) / (f_x1 - f_x0);
            if (isnan(x2) || isinf(x2)) break;

            // Update for next iteration
            x0[idx] = x1[idx];
            f_x0 = f_x1;
            float f_x2 = f[idx]; // Moved read after write
            x1[idx] = x2;
            f_x1 = f_x2;
        }
    }
}
