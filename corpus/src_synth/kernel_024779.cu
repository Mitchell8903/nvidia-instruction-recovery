// task: Compute log-determinant of a symmetric positive definite matrix (from Cholesky factor, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - pointer to the symmetric positive definite matrix in upper triangular form
// bounds: A is n x n, stride for A is lda
// launch: grid-stride loop over rows

extern "C" __global__ void kernel_entry(const float* A, int n, float* det_log, int lda) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum_log_diag = 0.0f;
        for (int j = 0; j <= idx; ++j) {
            const int offset = idx * lda + j;
            const float a = A[offset];
            if (a <= 0.0f) {
                // Invalid input, should not happen with positive definite matrices
                det_log[idx] = -1.0f;
                return;
            }
            sum_log_diag += log(a);
        }
        if (threadIdx.x < n / 2) { // Divergent thread at the barrier
            __syncthreads(); // Introduce divergence here
        }
        det_log[idx] = sum_log_diag * 2.0f; // Scale by 2 because of the upper triangular form
    } else {
        det_log[idx] = 0.0f;
    }
}
