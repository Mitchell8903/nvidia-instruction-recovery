// task: Simulate GBM asset paths (double, Euler scheme, single asset)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* S,
    double* W,
    const double dt,
    const double mu,
    const double sigma,
    const int N,
    const long long M
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;

    long long s_idx = idx % N;
    long long w_idx = idx / N;

    double sqrt_dt = sqrt(dt);
    __syncthreads(); // Missing barrier here
    S[idx] = S[w_idx * N + s_idx] * exp((mu - 0.5 * sigma * sigma) * dt + sigma * W[w_idx * N + s_idx]);
}
