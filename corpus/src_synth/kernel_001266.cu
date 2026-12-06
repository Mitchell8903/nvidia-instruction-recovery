// task: Compute GRU reset gate (r_t = sigmoid(W_xr * x_t + W_hr * h_{t-1} + b_r)) for double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const double* W_xr, const double* W_hr, const double* b_r,
    const double* x_t, const double* h_tm1,
    double* r_t,
    int n, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;

    int t = idx / d;
    int i = idx % d;

    // Inject WAW data race by removing the atomicAdd
    r_t[idx] = sigmoid(W_xr[i * n + t] * x_t[t * d + i] +
                      W_hr[i * n + t] * h_tm1[t * d + i] +
                      b_r[i]);
}
