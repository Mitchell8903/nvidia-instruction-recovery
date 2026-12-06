// task: Compute log-prior for initial state of state-space model (double, Multivariate Normal)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - pointer to input data array
// bounds: x is a pointer to an array of doubles, size is the number of elements in the array
// launch: grid and block sizes should be chosen such that threads cover all elements of x

extern "C" __global__ void kernel_entry(double *x, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Introduce out-of-bounds read by shifting the index by +1
    if (idx < size) {
        double value = x[idx + 1]; // Vulnerable line
        x[idx] = value * value;
    }
}
