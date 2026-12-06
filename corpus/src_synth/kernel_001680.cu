// task: Batched matrix multiply (C=A*B) for float32, using async copy to shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float sA[256];
    __shared__ float sB[256];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float Cvalue = 0.0f;

    for (int k = 0; k < K; k += blockDim.z) {
        int Aidx = row * K + k;
        int Bidx = k * N + col;

        sA[threadIdx.x] = (k < K) ? A[Aidx] : 0.0f;
        sB[threadIdx.x] = (k < K) ? B[Bidx] : 0.0f;

        if (threadIdx.x < blockDim.z) __syncthreads(); // Divergent thread

        for (int i = 0; i < blockDim.z; ++i) {
            Cvalue += sA[i] * sB[i];
        }

        __syncthreads();
    }

    C[row * N + col] = Cvalue;
}
