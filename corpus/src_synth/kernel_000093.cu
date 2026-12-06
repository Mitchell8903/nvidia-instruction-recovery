// task: Matrix copy (B=A) double
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, N - number of rows, M - number of columns
// bounds: N > 0, M > 0
// launch: grid size (N/256+1, M/256+1), block size (256, 256)

extern "C" __global__ void kernel_entry(double* A, double* B, int N, int M) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        B[row * M + col] = A[row * M + col]; // Removed atomic and condition
    }
}
