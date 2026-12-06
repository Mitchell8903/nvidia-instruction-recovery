// task: Compute RNN hidden state update (h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b_h)) for double.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline double tanh(double x) {
    return tanh(x);
}

extern "C" __global__ void kernel_entry(
    const double* W_hh, const int LdW_hh,
    const double* W_xh, const int LdW_xh,
    const double* b_h, const int Ldb_h,
    const double* h_tm1, const int Ldh_tm1,
    const double* x_t, const int Ldx_t,
    double* h_t, const int Ldh_t
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Ldh_t) return;

    double sum = 0.0;
    for (int j = 0; j < Ldh_tm1; ++j) {
        sum += W_hh[j * LdW_hh + idx] * h_tm1[j];
    }
    for (int j = 0; j <= Ldx_t; ++j) { // Change this to introduce out-of-bounds write
        sum += W_xh[j * LdW_xh + idx] * x_t[j]; // Shifted index by +1
    }
    sum += b_h[idx];

    h_t[idx] = tanh(sum);
}
