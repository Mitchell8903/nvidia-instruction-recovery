// task: Batched Midpoint Rule for double semicircle top half (sqrt(1-x^2)) for batched functions, each result stored separately
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input array of x coordinates (double), size: number of elements in x and y arrays, output: output array to store results (double)
// bounds: 0 <= x[i] <= 1 for all i, size > 0
// launch: grid stride loop with each thread processing one element

extern "C" __global__ void kernel_entry(double* x, int size, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double dx = 1.0 / static_cast<double>(size);
    double midpoint = x[idx] - dx / 2.0;
    if (midpoint < 0 || midpoint > 1) {
        output[idx] = 0.0;
        return;
    }

    double y_mid = sqrt(1 - midpoint * midpoint);
    output[idx] = y_mid * dx;
}
