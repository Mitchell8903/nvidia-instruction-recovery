// task: Compute saturation derivatives for Jacobian matrix (double, analytical formula)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_out - output gradient (double*)
//         x     - input values (double*)
//         y     - output values (double*)
// bounds: |x| <= 1, |y| <= 1 for all elements
// launch: grid-stride loop with block size 256

__device__ double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

__device__ double sigmoid_derivative(double y) {
    return y * (1.0 - y);
}

extern "C" __global__ void kernel_entry(double* d_out, const double* x, const double* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double y_val = y[i];
        d_out[i] = sigmoid_derivative(y_val);  // Removed __syncthreads()
    }
}
