// task: Linear search `unsigned int` array for first occurrence
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input unsigned int array, N - size of the array, target - value to find
// bounds: N > 0, A[i] is valid for all i in [0, N-1]
// launch: grid-stride loop with block size 256

__device__ int linear_search(unsigned int* A, unsigned int N, unsigned int target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) return -1; // Injection point: change '<' to '<='

    __shared__ unsigned int s_A[256];
    s_A[threadIdx.x] = A[idx];
    __syncthreads();

    int result = -1;
    if (s_A[threadIdx.x] == target) {
        result = idx;
    }
    __syncthreads();

    return result;
}

extern "C" __global__ void kernel_entry(unsigned int* A, unsigned int N, unsigned int target, int* result) {
    int res = linear_search(A, N, target);
    if (threadIdx.x == 0) {
        *result = res;
    }
}
