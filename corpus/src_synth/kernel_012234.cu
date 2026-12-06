// task: Test if sets A and B are equal, outputting true/false and first differing element.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: pointer to set A, b: pointer to set B, n: size of sets A and B
// bounds: n > 0, both sets are of size n
// launch: grid-stride loop, one thread per element
extern "C" __global__ void kernel_entry(const int* a, const int* b, int n, bool* result, int* first_diff) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) return; // Out-of-bounds read vulnerability

    __shared__ bool shared_result;
    __shared__ int shared_first_diff;

    if (threadIdx.x == 0) {
        shared_result = true;
        shared_first_diff = -1;
    }
    __syncthreads();

    if (!shared_result && idx != 0) return; // Ensure only one thread updates result

    if (a[idx] != b[idx]) {
        atomicMin(&shared_first_diff, idx);
        shared_result = false;
    }

    __syncthreads();

    *result = shared_result;
    if (*result == false && shared_first_diff == idx) {
        *first_diff = idx;
    }
}
