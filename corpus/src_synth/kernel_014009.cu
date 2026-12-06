// task: Float 1D Linear Predictive Coding (LPC) coefficients (autocorrelation method)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X - input signal of length N, h - LPC coefficients of length M+1, R - autocorrelation array of length M+1
// bounds: N >= M+1, M > 0
// launch: grid stride loop over M

extern "C" __global__ void kernel_entry(float* X, float* h, float* R, int N, int M) {
    long long m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M + 1) return;

    // Initialize R[m]
    R[m] = 0.0f;
    // Remove __syncthreads() here to create a race condition

    for (long long n = m; n < N; ++n) {
        R[m] += X[n] * X[n - m];
    }
}
