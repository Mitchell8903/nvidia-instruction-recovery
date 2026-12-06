// task: Compute matrix-vector product with int8 input matrix, float input vector, accumulate int32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - int8_t pointer to the input matrix, B - float pointer to the input vector, C - int* pointer to the output vector
// bounds: A is a square matrix of size N x N, B has length N, C has length N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int8_t* A, float* B, int* C) {
    const int N = 1024; // Assuming a fixed matrix size for simplicity
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    extern __shared__ int8_t shared_A[];
    int sum = 0;

    for (int row = tid; row < N; row += blockDim.x) {
        float temp_sum = 0.0f;
        for (int col = 0; col < N; ++col) {
            temp_sum += static_cast<float>(shared_A[col]) * B[col];
        }
        sum += static_cast<int>(temp_sum);
    }

    if (tid < N / 2) { // Divergent barrier
        __syncthreads();
    }

    if (tid == 0) {
        C[bid] = sum;
    }
}
