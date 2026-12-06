// task: Interior point method barrier function update (logarithmic, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input values
// bounds: none
// launch: 1D grid and block size
extern "C" __global__ void kernel_entry(double* x) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = x[idx + 1]; // Injected out-of-bounds read
    if (xi > 0.0) {
        x[idx] = log(xi);
    } else {
        x[idx] = -log(-xi);
    }
}
