// task: Intersection of two sorted int arrays, producing a count and the first few elements.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* a, int* b, int na, int nb, int k, int* count, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;

    int i = 0, j = 0, c = 0;
    while (i < na && j < nb && c <= k) { // Change '<' to '<='
        if (a[i] == b[j]) {
            result[c++] = a[i++];
            j++;
        } else if (a[i] < b[j]) {
            i++;
        } else {
            j++;
        }
    }

    count[0] = c;
}
