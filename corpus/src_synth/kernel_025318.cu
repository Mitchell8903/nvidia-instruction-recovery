// task: General: Apply L2 normalization to each row of a float matrix
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, N - number of rows, M - number of columns
// bounds: None
// launch: 1D grid with blockDim.x = min(1024, M) and gridDim.x = (M + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* A, int N, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int col = 0; col < M; ++col) {
        sum += A[row * M + col] * A[row * M + col];
    }

    __syncthreads();
    // Remove the if (threadIdx.x == 0) guard
    float norm = sqrtf(sum);
    if (norm > 1e-6) {
        for (int col = 0; col < M; ++col) {
            A[row * M + col] /= norm;
        }
    } else {
        for (int col = 0; col < M; ++col) {
            A[row * M + col] = 1.0f / sqrtf(M);
        }
    }

    __syncthreads();
}
