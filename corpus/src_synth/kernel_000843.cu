// task: Winograd transformation for input (G*g*G_T), float32.
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        sum += A[row * N + k] * A[k * N + col];
    }

    B[row * N + col] = sum;
}
