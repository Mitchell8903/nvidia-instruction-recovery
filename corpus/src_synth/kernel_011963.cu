// task: Union of two sorted long long arrays, optimized for L2 cache.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: output array, lenA: length of A, lenB: length of B
// bounds: lenA >= 0, lenB >= 0, A and B are sorted, C has enough space to hold lenA + lenB elements
// launch: grid-stride loop, each block processes a segment of the output array

extern "C" __global__ void kernel_entry(long long *A, long long *B, long long *C, int lenA, int lenB) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long A_end = static_cast<long long>(lenA);
    const long long B_end = static_cast<long long>(lenB);

    __shared__ long long s_A[256];
    __shared__ long long s_B[256];

    int ai = 0, bi = 0;

    if (threadIdx.x < lenA) {
        s_A[threadIdx.x] = A[idx];
    }
    if (threadIdx.x < lenB) {
        s_B[threadIdx.x] = B[idx];
    }

    __syncthreads();

    for (; ai < lenA && bi < lenB; ) {
        if (s_A[ai] <= s_B[bi]) {
            C[idx] = s_A[ai];  // WAW race: multiple threads can write to C[idx]
            ++ai;
        } else {
            C[idx] = s_B[bi];
            ++bi;
        }
        __syncthreads();
    }

    for (; ai < lenA; ++ai) {
        C[idx] = s_A[ai];  // WAW race: multiple threads can write to C[idx]
        __syncthreads();
    }

    for (; bi < lenB; ++bi) {
        C[idx] = s_B[bi];
        __syncthreads();
    }
}
