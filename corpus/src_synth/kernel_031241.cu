// task: Sparse Matrix-Vector Multiply (SPMV) DIA (double, y=A*x)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: pointer to diagonal elements of the sparse matrix
//         x: input vector
//         y: output vector
// bounds: A_val and x are at least as long as num_elements, y has at least num_elements elements
// launch: grid size should be 1, block size can be any positive integer
extern "C" __global__ void kernel_entry(const double* A_val, const double* x, double* y, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    double sum = 0.0;
    for (int i = idx; i <= num_elements; i += blockDim.x * gridDim.x) { // Vulnerability: off-by-one in loop upper-bound
        sum += A_val[i] * x[i]; // Vulnerability: out-of-bounds read due to off-by-one
    }
    y[idx] = sum;
}
