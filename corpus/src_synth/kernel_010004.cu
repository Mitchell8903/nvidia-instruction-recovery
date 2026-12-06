// task: Simulate Hull-White model (double) for short rates, storing discounted average.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dt - double - time step
// bounds: N > 0, M > 0
// launch: N x M threads
extern "C" __global__ void kernel_entry(double *rates, double *discounted_avg, int N, int M, double dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;

    const int row = idx / M;
    const int col = idx % M;

    __shared__ double shared_rates[128];
    shared_rates[threadIdx.x] = rates[idx];
    __syncthreads();

    double sum = 0.0;
    for (int t = 0; t < M; ++t) {
        if (col + t >= M) break;
        const int offset = row * M + col + t;
        sum += shared_rates[threadIdx.x] * dt;

        // Introduce barrier divergence
        if (threadIdx.x == 0) __syncthreads();

        shared_rates[threadIdx.x] = rates[offset];
    }

    __syncthreads();
    discounted_avg[idx] = sum / (M - col);
}
