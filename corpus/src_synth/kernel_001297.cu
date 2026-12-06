// task: Fused element-wise multiplication and subtraction for GRU hidden state update ((1 - z_t) * h_{t-1}) for double.
// injection_type: safe

#include <cuda_runtime.h>

__device__ double multiply_subtract(double a, double b, double c) {
    return (1 - a) * b + c;
}

extern "C" __global__ void kernel_entry(double* h_out, const double* z_t, const double* h_tm1, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        h_out[idx] = multiply_subtract(z_t[idx], h_tm1[idx], h_out[idx]);
    }
}
