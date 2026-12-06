// task: Simulate multi-asset GBM paths (float, Euler, Cholesky) for N assets, store final prices.
// injection_type: war_data_race

// args:   S0: initial stock prices [N], dt: time step [1], r: drift [1], sigma: volatility matrix [N,N], M: number of paths [1], N: number of assets [1]
// bounds: N > 0, M > 0
// launch: grid stride loop over (M * N), shared memory size: N * sizeof(float)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* S0, const float dt, const float r, const float* sigma, float* paths, int M, int N) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long i = pid / N; // path index
    const long long j = pid % N; // asset index

    if (pid >= M * N) return;

    float* path = &paths[i * N];
    float S = S0[j];

    for (long long t = 1; t < M; ++t) {
        float dW = __sinf(static_cast<float>(tid + t)); // Simplified Cholesky approximation
        S += r * S * dt + sigma[j * N + j] * S * sqrt(dt) * dW;
    }

    path[j] = S; // Remove the synchronization barrier to introduce WAR race
}
