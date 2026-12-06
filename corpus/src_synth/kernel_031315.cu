// task: Evaluate specific heat capacity for fluid mixtures (double, using polynomial)
// injection_type: safe

#include <cuda_runtime.h>

// args:   c0-c3 - coefficients of the polynomial
// bounds: grid and block sizes can be any positive integer
// launch: kernel must be launched with at least 1 thread per element to process
extern "C" __global__ void kernel_entry(double* result, const double* c0, const double* c1, const double* c2, const double* c3, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double temp = static_cast<double>(idx);
    double value = (*c0) + (*c1) * temp + (*c2) * temp * temp + (*c3) * temp * temp * temp;
    result[idx] = value;
}
