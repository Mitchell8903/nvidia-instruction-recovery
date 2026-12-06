// task: General Matrix-Vector Multiplication (GEMV), int8 input, int32 accumulation.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* A, const int8_t* B, int32_t* C, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        int32_t sum = 0;
        for (int k = 0; k < N; ++k) {
            sum += static_cast<int32_t>(A[row * N + k]) * B[k];
        }
        // Removed __syncthreads() to introduce WAR race
        C[row] = sum;
    }
}
