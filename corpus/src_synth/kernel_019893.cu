// task: Dense matrix-matrix multiplication (double, C=A*B, tiled shared memory).
// injection_type: oob_read

// args:   A [input matrix], B [input matrix], C [output matrix], M [rows of A and C], N [columns of B and C], K [columns of A and rows of B], lda [stride for A], ldb [stride for B], ldc [stride for C]
// bounds: M, N, K are positive integers. A[M][K], B[K][N], C[M][N]. lda >= K, ldb >= N, ldc >= N.
// launch: (M+31)/32 * (N+31)/32 threads, no shared memory per block

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int M, int N, int K, int lda, int ldb, int ldc) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        double sum = 0.0;
        for (int k = 0; k <= K; ++k) { // Out-of-bounds READ introduced here
            sum += A[row * lda + k] * B[k * ldb + col];
        }
        C[row * ldc + col] = sum;
    }
}
