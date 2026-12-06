// task: Matrix multiplication with sparse B in CSC format
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float multiplyAdd(float a, float b, float c) {
    return a * b + c;
}

extern "C" __global__ void kernel_entry(
    const float* A,
    const int* rowPtrB,
    const int* colIndB,
    const float* valB,
    float* C,
    int M,
    int K,
    int N
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        float sum = 0.0f;
        int i = idx / N;
        int j = idx % N;
        for (int k = rowPtrB[i]; k < rowPtrB[i + 1]; ++k) {
            int bCol = colIndB[k];
            if (bCol == j) {
                // Injected WAW race: remove atomicAdd
                C[idx] = multiplyAdd(A[bCol * K + i], valB[k], sum);
            }
        }
    }
}
