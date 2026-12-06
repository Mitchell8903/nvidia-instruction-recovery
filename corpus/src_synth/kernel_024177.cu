// task: Batched Bisection for N intervals, with each block working on a fixed number of intervals
// injection_type: raw_data_race

// args:   x (input array of interval bounds), n (number of intervals), tol (tolerance), output (output array of results)
// bounds: n > 0, tol > 0, x is well-formed (x[2*i] < x[2*i+1])
// launch: grid stride loop, each block processes a fixed number of intervals

#include <cuda_runtime.h>

__device__ float bisection(float a, float b, float f_a, float f_b, float tol) {
    while ((b - a) / 2 > tol) {
        float c = (a + b) / 2;
        float f_c = __fdividef(f_a * (b - c) + f_b * (c - a), b - a);
        if (f_c == 0.0f) return c;
        if ((f_c > 0 && f_a > 0) || (f_c < 0 && f_a < 0)) {
            a = c;
            f_a = f_c;
        } else {
            b = c;
            f_b = f_c;
        }
    }
    return (a + b) / 2;
}

extern "C" __global__ void kernel_entry(float* x, int n, float tol, float* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    int i = index;
    float a = x[2*i];
    float b = x[2*i+1];

    float f_a = __fdividef(1.0f, b - a);
    float f_b = __fdividef(-1.0f, b - a);

    output[i] = bisection(a, b, f_a, f_b, tol); // Removed __syncthreads()
}
