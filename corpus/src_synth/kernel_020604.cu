// task: Evaluate primitive overlap integrals for complex basis functions, complex double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y, z: coordinates of points
// bounds: x, y, z are within valid range
// launch: 1D block and grid sizes should be at least 1

extern "C" __global__ void kernel_entry(double* result, const double* x, const double* y, const double* z, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) return; // oob_read vulnerability: change "<" to "<="

    // Example primitive overlap integral calculation
    // For demonstration, assume the integral is just the product of coordinates
    result[idx] = x[idx] * y[idx] * z[idx];
}
