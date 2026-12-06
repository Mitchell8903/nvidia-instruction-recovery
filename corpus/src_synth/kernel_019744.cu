// task: Compute robust weights for BA residuals (double, fair loss function).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* residuals - input residuals array
//         double* weights  - output weights array
//         int n             - number of elements in residuals array
// bounds: n >= 0, residuals and weights arrays are valid pointers
// launch: any grid/block size

extern "C" __global__ void kernel_entry(float* residuals, double* weights, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Introduce out-of-bounds write by weakening the bounds check
        double residual = residuals[idx];
        double weight = 1.0 / (1.0 + abs(residual));
        weights[idx] = weight; // This write will access one past the allocated range for idx == n
    }
}
