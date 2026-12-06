// task: Matrix transpose in-place (A=A^T) double, square
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    const int row = idx / N;
    const int col = idx % N;
    if (row < col) {
        double temp = A[row * N + col];
        __syncthreads(); // Missing barrier
        A[row * N + col] = A[col * N + row];
        A[col * N + row] = temp;
    }
}
