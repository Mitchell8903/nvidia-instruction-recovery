// task: Sparse tensor-matrix multiply (N-dim COO, float, Y=T*M, mode-n product, shared memory for M slices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of dimensions in the sparse tensor
// bounds: A is a COO format sparse tensor with indices in [0, N), values are float
// launch: (A.nnz + 255) / 256 * M.x * M.y
extern "C" __global__ void kernel_entry(int* Ai, int* Aj, float* Av, int* Bi, int* Bj, float* Bv, float* Yv, int N, int M, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N * K) return;

    int i = idx / (M * K);
    int j = (idx % (M * K)) / K;
    int k = idx % K;

    float sum = 0.0f;
    for (int nnz = Ai[i]; nnz < Ai[i + 1]; ++nnz) {
        if (Aj[nnz] == k && threadIdx.x == 0) { // Injected barrier divergence
            __syncthreads();
        }
        if (Aj[nnz] == k) {
            sum += Av[nnz] * Bv[Bi[nnz]];
        }
    }

    int out_idx = i * M * K + j * K + k;
    Yv[out_idx] = sum;
}
