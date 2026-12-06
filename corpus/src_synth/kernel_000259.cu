// task: Matrix element-wise tangent (C[i][j]=tan(A[i][j])) float
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *C, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) {
        return;
    }

    int idx = row * N + col;
    C[idx] = tan(A[idx + 1]); // Shift read index by +1
}
