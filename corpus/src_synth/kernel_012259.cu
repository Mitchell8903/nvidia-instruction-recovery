// task: Difference of two sorted int arrays (B \ A) to a new sorted array.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int sizeA, int sizeB) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeB) return;

    const int Ai = idx / sizeA;
    const int Bi = idx % sizeA;

    __shared__ int sharedA[256];
    __shared__ int sharedB[256];

    sharedA[threadIdx.x] = A[Ai + threadIdx.x * blockDim.x];
    sharedB[threadIdx.x] = B[Bi + threadIdx.x * blockDim.x];

    // Removed the syncthreads here
    if (Ai < sizeA && Bi < sizeA) {
        while (sharedA[0] == sharedB[0]) {
            if (threadIdx.x > 0) {
                sharedA[threadIdx.x - 1] = sharedA[threadIdx.x];
                sharedB[threadIdx.x - 1] = sharedB[threadIdx.x];
            }
            // __syncthreads(); // Removed this line
            if (threadIdx.x == 0) {
                sharedA[blockDim.x - 1] = A[Ai + blockDim.x * blockIdx.x + blockDim.x - 1];
                sharedB[blockDim.x - 1] = B[Bi + blockDim.x * blockIdx.x + blockDim.x - 1];
            }
            __syncthreads();
        }

        if (sharedA[0] > sharedB[0]) {
            result[idx] = sharedA[0];
        }
    }
}
