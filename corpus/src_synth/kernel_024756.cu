// task: Perform robust regression M-estimator update step for double.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input data array
//        weights - weight array
//        params - current parameters array
//        new_params - output updated parameters array
// bounds: data and weights have size N, params and new_params have size P
// launch: grid-stride loop over data and weights, 1 block per parameter update

__device__ double robust_loss(double residual) {
    const double c = 1.4826; // Median absolute deviation of a standard normal distribution
    if (fabs(residual) < c) {
        return residual * residual;
    } else {
        return 2.0 * c * fabs(residual) - c * c;
    }
}

extern "C" __global__ void kernel_entry(double* data, double* weights, double* params, double* new_params, int N, int P) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * P) return;

    const int param_idx = idx % P;
    const int data_idx = idx / P;

    double sum_w = 0.0;
    double sum_wx = 0.0;

    for (int i = 0; i < N; ++i) {
        const double residual = data[data_idx * N + i] - params[param_idx];
        const double weight = weights[i];
        const double loss = robust_loss(residual);

        sum_w += weight;
        sum_wx += weight * residual;
    }

    // Missing __syncthreads() here allows race condition
    new_params[idx] = params[idx] + (sum_wx / sum_w);
}
