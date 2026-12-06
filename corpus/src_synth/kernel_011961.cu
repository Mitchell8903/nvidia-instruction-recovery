// task: Union of two sorted int arrays, merging disjoint segments concurrently.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, int m, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m + n) return;

    int i = idx < m ? 0 : idx - m;
    int j = idx >= m ? 0 : idx;
    while (i < m && j < n) {
        if (a[j] <= b[i]) {
            c[idx] = a[j++];
        } else {
            c[idx] = b[i++];
        }
        __syncthreads();
    }

    while (i < m) {
        c[idx] = a[j++];
        __syncthreads();
    }

    while (j < n) {
        c[idx] = b[i++];
        __syncthreads();
    }
}
