// task: Search `float` array for first element less than its neighbor `A[i] < A[i-1]`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of floats, n - number of elements in A
// bounds: n > 0
// launch: grid-stride loop; block size must be at least 2

__device__ int find_first_less_than_neighbor(const float* A, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 1 && A[idx] < A[idx - 1]) {
        return idx;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const float* A, int n, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1) {
        return;
    }

    if (A[idx] < A[idx - 1]) {
        atomicMin(result, idx);
    }
}
