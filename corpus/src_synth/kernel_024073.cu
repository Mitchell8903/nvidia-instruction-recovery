// task: Inverse Quadratic Interpolation for double, with a check for real roots only
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0, x1, x2 - input points (double)
// bounds: none
// launch: grid-stride loop over indices, shared memory not used
extern "C" __global__ void kernel_entry(double* x0, double* x1, double* x2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if any input is NaN or infinity
    if (isnan(x0[idx]) || isnan(x1[idx]) || isnan(x2[idx]) ||
        isinf(x0[idx]) || isinf(x1[idx]) || isinf(x2[idx])) {
        return;
    }

    // Inverse Quadratic Interpolation formula
    double x_new = ((x0[idx] * x1[idx] * (x1[idx] - x2[idx]) +
                    x1[idx] * x2[idx] * (x2[idx] - x0[idx]) +
                    x2[idx] * x0[idx] * (x0[idx] - x1[idx])) /
                   (x0[idx] * (x1[idx] - x2[idx]) *
                    (x1[idx] - x0[idx]) + x1[idx] * (x2[idx] - x0[idx]) *
                    (x2[idx] - x1[idx]) + x2[idx] * (x0[idx] - x1[idx]) *
                    (x0[idx] - x2[idx])));

    // Ensure the result is real
    if (isnan(x_new) || isinf(x_new)) {
        return;
    }

    // Store the result back to memory
    x0[idx + 1] = x_new;  // Out-of-bounds read by accessing x0[idx + 1]
}
