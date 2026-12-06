// task: Union of two sorted int arrays, filtering duplicates using a predicate.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool predicate(int a, int b) {
    return a <= b;
}

extern "C" __global__ void kernel_entry(
    const int* A, const int* B,
    int* C,
    size_t m, size_t n
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int ai = 0, bi = 0;

    while (ai < m && bi < n && idx < m + n) {
        if (predicate(A[ai], B[bi])) {
            C[idx] = A[ai];
            ++ai;
        } else {
            C[idx] = B[bi];
            ++bi;
        }
        // Removed __syncthreads()
        idx += blockDim.x * gridDim.x;
    }

    while (idx < m + n) {
        if (ai < m) {
            C[idx] = A[ai];
            ++ai;
        } else {
            C[idx] = B[bi];
            ++bi;
        }
        __syncthreads();
        idx += blockDim.x * gridDim.x;
    }
}
