// task: Tensor element-wise logical AND (C[i]=A[i] && B[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input tensor 1, B - input tensor 2, C - output tensor
// bounds: A, B, C are of the same dimensions
// launch: grid stride loop

__device__ bool logical_and(bool a, bool b) {
    return a && b;
}

extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        C[i] = logical_and(A[i], B[i]);
    }
}
