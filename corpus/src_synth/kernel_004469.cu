// task: Iterative merge sort two sorted int arrays into one (stable)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array 1, b - input array 2, c - output array, n1 - size of a, n2 - size of b
// bounds: a and b are sorted, n1 and n2 are non-negative
// launch: grid-stride loop; no shared memory

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, int n1, int n2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 + n2) return;

    int i = idx < n1 ? a[idx] : INT_MAX;
    int j = idx - n1 < n2 ? b[idx - n1] : INT_MAX;

    // Inject WAW data race
    c[idx] = threadIdx.x % 2 == 0 ? i : j; // Change one index to introduce WAW
}
