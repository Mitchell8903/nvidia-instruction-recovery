// task: Compute conditional expected continuation value for LSM (polynomial regression, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data array
//         out_val: output result array
//         n_points: number of points
// bounds: n_points > 0
// launch: grid-stride loop, single block

__device__ float poly_reg(float x, float* coeffs, int degree) {
    float result = coeffs[degree];
    for (int i = degree - 1; i >= 0; --i) {
        result *= x;
        result += coeffs[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_val, int* labels, float* coeffs, int n_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    if (idx <= n_points) {  // Introduce an out-of-bounds read vulnerability
        float x = in_data[idx];
        int label = labels[idx];

        if (label == 0) {
            out_val[idx] = poly_reg(x, coeffs, 3);
        } else {
            out_val[idx] = poly_reg(x, coeffs, 2);
        }
    }
}
