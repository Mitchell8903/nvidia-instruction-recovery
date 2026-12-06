// task: Fill Smith-Waterman score matrix using shared memory tiling (int, row-major)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: input sequence A, b: input sequence B, m: length of sequence A, n: length of sequence B, gap: gap penalty, match: match score, mismatch: mismatch score, score_matrix: output score matrix
// bounds: 0 <= i < m, 0 <= j < n
// launch: (m+127)/128 * ((n+255)/256), 256

extern "C" __global__ void kernel_entry(const int* a, const int* b, int m, int n, int gap, int match, int mismatch, int* score_matrix) {
    extern __shared__ int sh[];

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= m || j >= n) return;

    int offset = threadIdx.y * blockDim.x + threadIdx.x;
    // Injected out-of-bounds read: change `if (i == 0 || j == 0)` to `if (i <= 0 || j <= 0)`
    sh[offset] = (i <= 0 || j <= 0) ? -128 : score_matrix[(i-1)*n + j-1];
    __syncthreads();

    if (i > 0 && j > 0) {
        int diag = sh[offset - blockDim.x + 1] + ((a[i-1] == b[j-1]) ? match : mismatch);
        int up = sh[offset - blockDim.x] - gap;
        int left = sh[offset - 1] - gap;

        sh[offset] = max(diag, max(up, left));
    }

    __syncthreads();
    score_matrix[i*n + j] = sh[offset];
}
