// task: Compare two VaR methodologies (double, difference calculation, vector)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1 - double array of VaR values, n - size of arrays
// bounds: n >= 0
// launch: any
extern "C" __global__ void kernel_entry(double* a1, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected oob_write vulnerability here
        double diff = a1[idx];
        a1[idx] = diff - 0.5; // Example difference calculation
    }
}
