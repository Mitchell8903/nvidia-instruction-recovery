// task: Calculate the free energy difference between two states using BAR (Bennett Acceptance Ratio) (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

extern "C" __global__ void kernel_entry(double* x1, int N, double beta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute BAR estimator
    double log_w1 = -beta * x1[idx];
    double w1 = exp(log_w1);
    double sum_w1 = 0.0;
    for (long long i = 0; i < N; ++i) {
        sum_w1 += exp(-beta * x1[i]);
    }
    double bar_est = w1 / (sum_w1 / N);

    // Store result in shared memory
    extern __shared__ double s_bar_est[];
    s_bar_est[threadIdx.x] = bar_est;

    // Move syncthreads before the write to introduce raw data race
    __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0) {
        x1[idx] = s_bar_est[0];
    }
}
