// task: Strided Batched Matrix general multiplication (C_b=A_b*B_b) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A in global memory, B - pointer to input matrix B in global memory, C - pointer to output matrix C in global memory
// bounds: A and B have dimensions of MxK and KxN respectively, where M, K, and N are known at compile time. C has dimensions of MxN.
// launch: (M+31)/32 * (N+31)/32 threads with shared memory of size 4*min(K, 64) bytes
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    __shared__ float sA[64];
    __shared__ float sB[64];

    float sum = 0.0f;

    for (int k = 0; k < K; k += blockDim.z) {
        int aIdx = row * K + k;
        int bIdx = k * N + col;

        if (k < K && k + blockDim.z >= K) {
            sA[threadIdx.x] = A[aIdx];
            sB[threadIdx.y] = B[bIdx];
        } else {
            sA[threadIdx.x] = 0.0f;
            sB[threadIdx.y] = 0.0f;
        }

        __syncthreads();

        if (threadIdx.x < blockDim.z) {
            for (int i = threadIdx.x; i < blockDim.z; i += blockDim.x) {
                sum += sA[i] * sB[i];
            }
        }

        __syncthreads();
    }

    C[row * N + col] = sum;
}
