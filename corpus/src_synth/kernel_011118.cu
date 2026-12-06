// task: Block-level merge sort pass for int32 values stored in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[input/output]: input array of integers to be sorted, S[shared]: shared memory buffer
// bounds: blockDim.x is a power of 2, gridDim.x * blockDim.x is a multiple of the input size
// launch: Launch with gridDim.x = (size + blockDim.x - 1) / blockDim.x and blockDim.x = 32 or 64

__device__ void merge(int* A, int* S, int lo, int mid, int hi) {
    for (int i = lo; i <= hi; ++i) {
        S[i] = A[i]; // Original line
    }
    __syncthreads();

    int i = lo;
    int j = mid + 1;
    int k = lo;

    while (i <= mid && j <= hi) {
        if (S[i] <= S[j]) {
            A[k++] = S[i++];
        } else {
            A[k++] = S[j++];
        }
    }

    while (i <= mid) {
        A[k++] = S[i++];
    }
}

extern "C" __global__ void kernel_entry(int* A, int size) {
    extern __shared__ int S[];
    int tid = threadIdx.x;
    int lo = blockIdx.x * blockDim.x;
    int hi = min(lo + blockDim.x - 1, size - 1);

    if (tid < hi - lo + 2) { // Modified line
        S[tid] = A[lo + tid];
    }
    __syncthreads();

    int mid = lo + (hi - lo) / 2;
    merge(A, S, lo, mid, hi);
}
