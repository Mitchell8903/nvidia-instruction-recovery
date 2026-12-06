// task: Vector scatter add (atomicAdd(A[idx[i]], C[i])) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - output array, idx - index array, C - input array
// bounds: 0 <= idx[i] < N, where N is the size of array A
// launch: grid-stride loop with block size equal to or greater than N

__device__ void scatter_add(float* A, const int* idx, const float* C, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (; tid < n; tid += blockDim.x * gridDim.x) {
        if (idx[tid] <= n) {  // Change from "<" to "<="
            atomicAdd(&A[idx[tid]], C[tid]);
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, const int* idx, const float* C, int n) {
    scatter_add(A, idx, C, n);
}
