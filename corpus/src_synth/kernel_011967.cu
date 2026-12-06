// task: Union of two sorted int arrays, using __shfl_sync for merge comparisons.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a: first sorted array, b: second sorted array, c: output array, n1: size of a, n2: size of b
// bounds: 0 <= a[i], b[i] < 2^31 for all i; n1 + n2 <= 2^31
// launch: grid-stride loop with uniform block and thread counts

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, int n1, int n2) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // Initialize shared memory
    __shared__ int sa[256];
    __shared__ int sb[256];

    int i1 = tid + bid * blockDim.x;
    int i2 = tid + bid * blockDim.x;

    if (i1 < n1) {
        sa[tid] = a[i1];
    } else {
        sa[tid] = 2147483647; // INT_MAX
    }
    if (i2 < n2) {
        sb[tid] = b[i2];
    } else {
        sb[tid] = 2147483647; // INT_MAX
    }

    // Removed __syncthreads() here

    int ic = bid * blockDim.x + tid;
    while (ic < n1 + n2) {
        if (sa[tid] <= sb[tid]) {
            c[ic] = sa[tid];
            i1 += stride;
            if (i1 < n1) {
                sa[tid] = a[i1];
            } else {
                sa[tid] = 2147483647; // INT_MAX
            }
        } else {
            c[ic] = sb[tid];
            i2 += stride;
            if (i2 < n2) {
                sb[tid] = b[i2];
            } else {
                sb[tid] = 2147483647; // INT_MAX
            }
        }
        ic += blockDim.x * gridDim.x;
    }

    __syncthreads();
}
