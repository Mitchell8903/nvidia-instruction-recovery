// task: Calculate LSTM input gate (i_t = sigmoid(W_xi * x_t + W_hi * h_{t-1} + b_i)) for double.
// injection_type: safe

#include <cuda_runtime.h>

__device__ double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

extern "C" __global__ void kernel_entry(const double* W_xi, const double* W_hi, const double* b_i,
                                        const double* x_t, const double* h_tm1, double* i_t,
                                        int n_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    double wxi = 0.0, whi = 0.0;
    for (int j = 0; j < n_features; ++j) {
        wxi += W_xi[j * n_features + idx] * x_t[j];
        whi += W_hi[j * n_features + idx] * h_tm1[j];
    }

    i_t[idx] = sigmoid(wxi + whi + b_i[idx]);
}
