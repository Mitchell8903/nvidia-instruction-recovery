// task: Row-wise average reduction of 2D float matrix
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (float), N - rows, M - columns
// bounds: A is a valid pointer, N > 0, M > 0
// launch: N blocks of M threads each

extern "C" __global__ void kernel_entry(float* A, int N, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int col = 0; col < M; ++col) {
        sum += A[row * M + col];
    }
    // Removed __syncthreads()
    A[row * M] = sum / M;
}
