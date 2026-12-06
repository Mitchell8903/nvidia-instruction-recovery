// task: Batched vector scale and bias (C_b[i]=alpha*A_b[i]+beta) for float
// injection_type: divergent_thread

// args:   A_b: input vectors, C_b: output vectors, alpha: scale factor, beta: bias factor, N: number of elements per vector, M: number of vectors
// bounds: N > 0, M > 0
// launch: gridDim.x = (M + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* A_b, float* C_b, float alpha, float beta, int N, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        for (long long i = 0; i < N; ++i) {
            if (threadIdx.x % 2 == 0) {
                __syncthreads();
            }
            C_b[idx * N + i] = alpha * A_b[idx * N + i] + beta;
        }
    }
}
