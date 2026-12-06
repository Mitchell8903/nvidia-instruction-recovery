// task: Element-wise matrix convert (B[i][j]=(float)A[i][j]) int to float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input integer matrix, B: output float matrix
// bounds: A and B are 2D arrays with dimensions MxN
// launch: grid size (M+blockDim.x-1)/blockDim.x, N; block size blockDim.x, 1

extern "C" __global__ void kernel_entry(int* A, float* B, int M, int N) {
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i <= M) { // Change to i <= M
        for (int j = 0; j < N; ++j) {
            B[i * N + j] = static_cast<float>(A[i * N + j]);
        }
    }
}
