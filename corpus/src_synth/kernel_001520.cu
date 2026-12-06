// task: Compute Batched GEMV using int8 with explicit scales for inputs/weights/outputs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (input matrix), B (weight matrix), C (output matrix)
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = ceil(M / blockDim.x), gridDim.y = ceil(N / blockDim.y)

__device__ int8_t multiply(int8_t a, int b, int scale_a) {
    return (int)(a * b * scale_a) >> 16;
}

extern "C" __global__ void kernel_entry(
    const int8_t* A,
    const int8_t* B,
    const int32_t* scales_A,
    const int8_t* scales_B,
    int32_t* C,
    int M,
    int N,
    int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        int32_t sum = 0;
        for (int k = 0; k < K; ++k) {
            int8_t a = A[row * K + k];
            int b = B[k * N + col];
            int scale_a = scales_A[row * K + k];
            int scale_b = scales_B[col];
            sum += multiply(a, b, scale_a) * scale_b;
        }
        C[row * N + col] = (int8_t)(sum >> 16);
    }

    // Injected barrier-divergence bug
    if (threadIdx.x < K) {
        __syncthreads();
    }
}
