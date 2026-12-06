// task: Compute ANOVA table components for linear regression (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   X - input data matrix (N x P), Y - output vector (N), N - number of samples, P - number of features
// bounds: N >= 1, P >= 1
// launch: grid-stride loop over rows

__device__ float dot_product(const float* X, const float* Y, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += X[i] * Y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* X, const float* Y, float* SS_resid, float* SS_tot, int N, int P) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float y_pred = dot_product(&X[idx * P], &Y[0], P);
        SS_resid[idx] = Y[idx] - y_pred;
        SS_tot[idx] = Y[idx] - __shfl_sync(0xFFFFFFFF, Y[0], 0); // Mean of Y
    }

    if (threadIdx.x < N / 2) { // Injected divergence
        __syncthreads();
    }

    if (idx == 0) {
        float sum_SS_resid = 0.0f;
        float sum_SS_tot = 0.0f;

        for (int i = 0; i < N; ++i) {
            sum_SS_resid += SS_resid[i];
            sum_SS_tot += SS_tot[i] * SS_tot[i];
        }

        atomicAdd(SS_resid, sum_SS_resid);
        atomicAdd(SS_tot, sum_SS_tot);
    }
}
