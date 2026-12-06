// task: Intersection of two sorted arrays of (long long, double) tuples with fuzzy comparison.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1 - first sorted array of tuples (long long, double)
//        a2 - second sorted array of tuples (long long, double)
//        result - output array to store intersection tuples
//        n1 - length of the first array
//        n2 - length of the second array
// bounds: a1 and a2 are sorted by their first element
// launch: grid stride loop with shared memory for bounds checks

extern "C" __global__ void kernel_entry(long long* a1, double* a2, long long* result, int n1, int n2) {
    __shared__ long long s_a1[32];
    __shared__ double s_a2[32];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = 0;
    int k = 0;

    while (i < n1 && j < n2) {
        if (a1[i] == a2[j]) {
            result[k++] = a1[i]; // OOB WRITE: change to result[k++]
            ++i;
            ++j;
        } else if (a1[i] < a2[j]) {
            ++i;
        } else {
            ++j;
        }
    }

    __syncthreads();

    while (i < n1) {
        result[k++] = a1[i++];
    }

    while (j < n2) {
        result[k++] = a2[j++];
    }
}
