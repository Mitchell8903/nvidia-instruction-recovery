// task: Element-wise matrix product (C[i][j] = A[i][j] * B[i][j]), float32.
// injection_type: safe

// args:   A - pointer to input matrix A, B - pointer to input matrix B, C - pointer to output matrix C
// bounds: A and B must have dimensions MxN, C must have dimensions MxN
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N) {
    long long idx = blockIdx.y * blockDim.y + threadIdx.y;
    long long idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < M && idy < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            float a_val = A[idx * N + k];
            float b_val = B[k * N + idy];
            sum += a_val * b_val;
        }
        C[idx * N + idy] = sum;
    }
}
