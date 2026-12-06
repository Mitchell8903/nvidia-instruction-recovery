// task: Unique elements extraction from a sorted array (int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input sorted array of integers, N - number of elements in A
// bounds: A is sorted and contains no more than N unique elements
// launch: N <= 1024, grid-stride loop

__device__ int get_unique_index(int idx, const int* A) {
    if (idx > 0 && A[idx] == A[idx - 1]) {
        return -1;
    }
    return idx;
}

extern "C" __global__ void kernel_entry(const int* A, int* result, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    for (int idx = tid; idx < N; idx += stride) {
        int unique_idx = get_unique_index(idx, A);
        if (unique_idx != -1) {
            result[unique_idx + 1] = A[idx]; // OOB WRITE
        }
    }

    __syncthreads();
}
