// task: Batched matrix multiply (C=A*B) for float32, transposed B (C=A*B^T)
// injection_type: divergent_thread

// args:   A (const float*), B (const float*), C (float*), M (int), N (int), K (int)
// bounds: M > 0, N > 0, K > 0
// launch: grid(M, N); block(K, 1)

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    for (int col = 0; col < N; ++col) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[col * K + k];
        }
        if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
        C[row * N + col] = sum;
    }
}
