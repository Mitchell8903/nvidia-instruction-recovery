// task: Householder vector generation for QR (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* A, float* tau,
    int m, int n, int lda) {

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || m <= 0) return;

    float h = 0.0f;
    for (long long j = idx; j < lda; ++j) {
        if (j >= m) continue;
        h += A[j * lda + idx] * A[j * lda + idx];
    }
    // Removed __syncthreads()

    h = sqrt(h);
    float alpha = -copysignf(h, A[idx * lda + idx]);
    float beta = 1.0f / (h * (alpha + A[idx * lda + idx]));
    tau[idx] = beta;

    for (long long j = idx; j < lda; ++j) {
        if (j >= m) continue;
        A[j * lda + idx] -= alpha * A[j * lda + idx];
    }
    // Removed __syncthreads()

    for (long long i = idx + 1; i < lda; ++i) {
        float sum = 0.0f;
        for (long long j = idx; j < lda; ++j) {
            if (j >= m) continue;
            sum += A[j * lda + i] * A[j * lda + idx];
        }
        // Removed __syncthreads()

        sum *= beta;
        for (long long j = idx; j < lda; ++j) {
            if (j >= m) continue;
            A[j * lda + i] -= sum * A[j * lda + idx];
        }
    }
}
