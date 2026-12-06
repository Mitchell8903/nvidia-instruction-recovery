// task: Matrix element-wise log (C[i][j]=log(A[i][j])) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input matrix, C: output matrix, N: matrix dimension
// bounds: N > 0
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N) * N) {
        const int row = idx / N;
        const int col = idx % N;
        if (row < col) { // Introduce divergence
            __syncthreads(); // Barrier inside conditional branch
        }
        C[idx] = logf(A[idx]);
    }
}
