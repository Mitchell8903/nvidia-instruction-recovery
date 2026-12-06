// task: Matrix copy with specific stride for source (B=A) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - source matrix, B - destination matrix, strideA - stride of source matrix, width - number of columns in matrices
// bounds: A and B must be allocated with sufficient size to hold the data.
// launch: gridDim.x * blockDim.x >= width

__device__ void copyElement(float* A, float* B, long long index, int strideA) {
    __syncthreads(); // Remove this barrier to introduce WAR
    B[index] = A[index * strideA];
}

extern "C" __global__ void kernel_entry(float* A, float* B, int strideA, int width) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(width)) {
        copyElement(A, B, index, strideA);
    }
}
