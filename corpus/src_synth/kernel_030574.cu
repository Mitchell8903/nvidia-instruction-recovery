// task: CEM solve system using conjugate gradient method (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x [out], b [in], A [in]
// bounds: n > 0, lda >= n
// launch: grid-stride loop, linear memory access
extern "C" __global__ void kernel_entry(float* x, const float* b, const float* A, int n, int lda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float r = 0.0f, p = 0.0f, Ap = 0.0f, alpha = 0.0f, beta = 0.0f;
    float r_old = b[idx];

    for (int k = 0; k < n; ++k) {
        if (idx >= lda * k + k) Ap += A[lda * k + idx] * x[k];
        if (idx == k) r += r_old * r_old;
        __syncthreads(); // Removed
        if (idx == k) p = r_old;
        __syncthreads();

        for (int i = 0; i < n; ++i) {
            if (idx >= lda * i + i) x[i] -= alpha * A[lda * i + idx];
        }
        __syncthreads();

        if (idx >= lda * k + k) Ap += A[lda * k + idx] * x[k];
        if (idx == k) r = b[idx];
        __syncthreads();
        if (idx == k) {
            alpha = r / Ap;
            p *= alpha;
            p += r;
        }
        __syncthreads();

        for (int i = 0; i < n; ++i) {
            if (idx >= lda * i + i) x[i] -= alpha * A[lda * i + idx];
        }
    }

    x[idx] = b[idx];
}
