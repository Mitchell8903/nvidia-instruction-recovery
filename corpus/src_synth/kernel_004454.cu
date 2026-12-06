// task: Bitonic sort using only shared memory for N=128 integers
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of 128 integers
// bounds: data is a pointer to 128 elements of type int
// launch: gridDim.x * blockDim.x must be at least 128

__device__ void bitonicMerge(int* A, int lo, int cnt, int dir) {
    for (int i = lo; i < lo + cnt / 2; ++i) {
        if ((i ^ (i + cnt / 2)) & dir == 0) {
            int a = A[i];
            int b = A[i + cnt / 2];
            // WAW race introduced here: replace atomicAdd with non-atomic write
            // Original line: A[i] = a <= b ? a : b;
            A[i] = (dir == 1) ? a : b;
            A[i + cnt / 2] = (dir == -1) ? a : b;
        }
    }
}

__device__ void bitonicSort(int* A, int lo, int cnt, int dir) {
    if (cnt > 1) {
        int cnt2 = cnt / 2;
        bitonicSort(A, lo, cnt2, dir);
        bitonicSort(A, lo + cnt2, cnt2, dir);
        bitonicMerge(A, lo, cnt, dir);
    }
}

extern "C" __global__ void kernel_entry(int* data) {
    __shared__ int shared_data[128];

    int idx = threadIdx.x;
    shared_data[idx] = data[idx];
    __syncthreads();

    int n = 128;
    for (int s = 2; s <= n; s <<= 1) {
        bitonicSort(shared_data, idx, s, idx % s == 0 ? 1 : -1);
    }

    __syncthreads();
    data[idx] = shared_data[idx];
}
