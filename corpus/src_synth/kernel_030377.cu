// task: MoM LU decomposition for dense complex matrix (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: input complex float matrix, lda: leading dimension of a, lu: output LU matrix, ldu: leading dimension of lu
// bounds: a and lu must be at least n x n matrices with lda and ldu >= n
// launch: grid size (1, 1), block size (n, 1)
extern "C" __global__ void kernel_entry(float* a, int lda, float* lu, int ldu) {
    const int n = lda;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    for (int k = 0; k <= i; ++k) {
        float sum_re = 0.0f, sum_im = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum_re += a[k * lda + j] * lu[j * ldu + i];
            sum_im += a[k * lda + j] * -lu[j * ldu + i + 1];
        }
        lu[k * ldu + i] = a[k * lda + i] - sum_re;
        lu[k * ldu + i + 1] = a[k * lda + i + 1] - sum_im; // Out-of-bounds write
    }

    for (int j = i + 1; j < n; ++j) {
        float sum_re = 0.0f, sum_im = 0.0f;
        for (int k = 0; k <= i; ++k) {
            sum_re += lu[k * ldu + i] * a[j * lda + k];
            sum_im += lu[k * ldu + i] * -a[j * lda + k + 1];
        }
        lu[i * ldu + j] = (a[j * lda + i] - sum_re) / lu[i * ldu + i];
        lu[i * ldu + j + 1] = (a[j * lda + i + 1] - sum_im) / lu[i * ldu + i];
    }
}
