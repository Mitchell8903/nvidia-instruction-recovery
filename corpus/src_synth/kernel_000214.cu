// task: Matrix Frobenius norm (sqrt(sum(A[i][j]^2))) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to input matrix, N - size of the square matrix
// bounds: 0 <= i < N, 0 <= j < N
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N * N)) return;

    int i = idx / N;
    int j = idx % N;

    float val = A[idx];
    __shared__ float shared_sum[256];

    __syncthreads();
    if (threadIdx.x < 256) {
        shared_sum[threadIdx.x] = val * val;
    } else {
        shared_sum[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        A[i * N + j + 1] = shared_sum[0]; // Out-of-bounds write
    }
}
