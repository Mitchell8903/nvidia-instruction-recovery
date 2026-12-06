// task: Evaluate log-likelihood for a non-linear state-space model (double, Extended Kalman Filter)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double *y        - Pointer to the observed data array.
//         double *x        - Pointer to the state variable array.
//         int N           - Number of time steps.
//         int M           - Dimensionality of the state space.
// bounds: N > 0, M > 0
// launch: (N + blockDim.x - 1) / blockDim.x blocks, blockDim.x threads per block

__device__ double log_likelihood(double *y, double *x, int idx, int M) {
    double log_like = 0.0;
    for (int i = 0; i < M; ++i) {
        double diff = y[idx] - x[i];
        log_like += -0.5 * diff * diff / 1.0 + -0.5 * log(2.0 * M_PI);
    }
    return log_like;
}

extern "C" __global__ void kernel_entry(double *y, double *x, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        __shared__ double s_log_likelihood[32];
        int tid = threadIdx.x % 32;
        s_log_likelihood[tid] = log_likelihood(y, x, idx, M);
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_log_likelihood[tid] += s_log_likelihood[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            atomicAdd(y + N, s_log_likelihood[0]);
        }
    }
}
