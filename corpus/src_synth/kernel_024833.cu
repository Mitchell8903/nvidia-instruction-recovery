// task: Generate interaction terms with polynomial expansion for double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input values (double), n: number of elements in x
// bounds: x is a valid pointer to an array of at least n doubles, n > 0
// launch: block size can be up to 256

extern "C" __global__ void kernel_entry(double* x, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double result = 0.0;
        for (int i = 0; i <= 3; ++i) { // Polynomial degree 3
            result += x[idx] * (i + 1); // Out-of-bounds read here
        }
        output[idx] = result;
    }
}
