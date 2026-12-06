// task: Union of two int arrays, where one is a list of elements to add to a base set.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int find(int* arr, int size, int value) {
    for (int i = 0; i < size; ++i) {
        if (arr[i] == value) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int N, int M, int* result, int* count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N + M) {
        int value = idx < N ? A[idx] : B[idx - N];
        if (find(A, N, value) == -1) {
            if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent thread
            for (long long j = 0; j < N + M; ++j) {
                if (result[j] == 0) {
                    result[j] = value;
                    *count += 1;
                    break;
                }
            }
            if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent thread
        }
    }
}
