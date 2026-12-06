// task: False Position for float, with a condition to reset interval if bounds become too wide
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x1 (float): initial lower bound of the interval
//         x2 (float): initial upper bound of the interval
//         f1 (float): function value at x1
//         f2 (float): function value at x2
//         tol (float): tolerance for convergence
// bounds: 0 < |x1|, 0 < |x2|, |f1| != |f2|
// launch: grid-stride loop; x1, x2, f1, f2, tol are global arrays

__device__ float false_position(float x1, float x2, float f1, float f2) {
    if (fabs(f1) < fabs(f2)) return x1;
    return x2;
}

extern "C" __global__ void kernel_entry(float* x1, float* x2, float* f1, float* f2, float* tol, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float a = false_position(x1[idx], x2[idx], f1[idx], f2[idx]);
    float b = f1[idx] / (f1[idx] - f2[idx]) * (x2[idx] - x1[idx]);

    __syncthreads(); // Remove this barrier

    if (fabs(b) > fabs(a)) {
        x1[idx] = a;
        f1[idx] = b;
    } else {
        x2[idx] = b;
        f2[idx] = -b;
    }
}
