// task: Generate Sobol sequence points (double, quasi-Monte Carlo)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input vector of doubles
// bounds: x is a pointer to an array of doubles with length n
// launch: grid-stride loop over n elements

__device__ double sobol(double base, long long index) {
    double result = 0.0;
    for (; index > 0; index >>= 1, base *= 2.0) {
        if (index & 1)
            result += 1.0 / base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(double* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    double sobol_value = sobol(2.0, idx + 1); // Shift read index by +1
    x[idx] = sobol_value;
}
