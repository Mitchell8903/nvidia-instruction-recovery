// task: Compute log-prior for non-negative factors (double, Exponential)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input factors as double array; size - number of elements in the array
// bounds: size >= 0
// launch: grid-stride loop with each thread processing one element

extern "C" __global__ void kernel_entry(double* x, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size && x[idx] >= 0.0) { // Injection here
        double log_prior = -x[idx];
        x[idx] = log_prior;
    }
}
