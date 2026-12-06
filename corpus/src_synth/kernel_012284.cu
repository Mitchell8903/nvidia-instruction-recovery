// task: Difference of N unsorted int arrays (A \ (B U C U ...)).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: input array 3, ..., n: number of arrays
// bounds: A and all other arrays have length N
// launch: grid size (N / blockDim.x), block size (blockDim.x)

__device__ __forceinline__ bool is_in_array(int *array, int n, int value) {
    for (int i = 0; i < n; ++i) {
        if (array[i] == value) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int *A, int *B, int *C, int N, int out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    bool in_B_or_C = is_in_array(B, N, A[idx]) || is_in_array(C, N, A[idx]);
    if (!in_B_or_C) {
        atomicAdd(&out + 1, 1); // Out-of-bounds write
    }
}
