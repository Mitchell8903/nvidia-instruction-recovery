// task: Newton-Raphson for float, using automatic differentiation (simplified, e.g., for polynomials)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0 - initial guess for root, f - function value at x0, df - derivative at x0
// bounds: grid size and block size must be 1
// launch: one thread per element
extern "C" __global__ void kernel_entry(float *x0, float *f, float *df) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Ensure we are within bounds (intentionally removed)
    float x_next = *x0 - (*f / *df);
    *x0 = x_next;  // Out-of-bounds read here if idx == 0
}
