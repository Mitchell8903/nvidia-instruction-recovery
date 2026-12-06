// task: Sparse tensor-matrix multiply (N-dim COO, float, Y=T*M, with explicit memory space qualifiers)
// injection_type: divergent_thread

// args:   N - number of non-zero elements in sparse tensor T, M - matrix M dimensions
// bounds: 0 <= i < N, 0 <= j < M[1], 0 <= k < M[0]
// launch: gridDim.x * blockDim.x = N

extern "C" __global__ void kernel_entry(int N, float* __restrict__ T_values, int* __restrict__ T_indices, float* __restrict__ M, float* __restrict__ Y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < M[0]; ++k) {
        const int idx = T_indices[i] * M[1] + k;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        sum += T_values[i] * M[idx];
    }
    Y[i] = sum;
}
