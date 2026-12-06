// task: Calculate compositional mass transfer coefficients (double, kinetic model)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (input array of double), n (size of array)
// bounds: n > 0
// launch: grid stride loop, each thread processes one element

__device__ double calcTransferCoeff(double x) {
    return x * x; // Example transfer coefficient formula
}

extern "C" __global__ void kernel_entry(const double* __restrict__ x, double* __restrict__ y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected out-of-bounds read
        y[idx] = calcTransferCoeff(x[idx]);
    }
}
