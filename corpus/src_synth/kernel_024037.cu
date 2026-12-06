// task: Brent's method for float, explicitly logging each iteration's interval to global memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   a (float): left bound of the interval [a, b]
//         b (float): right bound of the interval [a, b]
//         f (float*): pointer to function values at points x and y
//         x (float*): pointer to point x where f(x) = 0 is sought
//         y (float*): pointer to point y where f(y) = 0 is sought
//         logIter (char*): pointer to global memory for logging iterations
// bounds: a < b, *f(a) * *f(b) < 0
// launch: 1 block, grid-stride loop over [a, b]
extern "C" __global__ void kernel_entry(float a, float b, const float* f, float* x, float* y, char* logIter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx < 128) { // Assuming block size of 128
        float fa = a;
        float fb = b;
        float fx, fy;

        for (int i = 0; i < 64; ++i) {
            __syncthreads();
            fx = fa + ((fb - fa) * f[idx]);
            fy = fa + ((2.0f * fx - fa - fb) * f[idx]);
            logIter[i] = (char)((fa + fx) / 2); // Log midpoint
            if ((fx - fa) * (fy - fx) < 0) {
                fb = fx;
            } else {
                fa = fx;
            }
        }

        __syncthreads();
        x[idx] = fa;
        y[idx] = fb;
    }
}
