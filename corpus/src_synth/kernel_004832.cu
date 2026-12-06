// task: Linear search `int` array for first element where `A[i] % k == 0`
// injection_type: divergent_thread

// args:   A: input int array; n: number of elements in A; k: divisor
// bounds: n > 0, k > 0
// launch: grid-stride loop, block size multiple of warp size

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int n, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    while (idx < n) {
        if ((A[idx] % k) == 0) {
            A[0] = idx; // Store the index in the first element of the array
            __syncthreads(); // Introduce barrier divergence here
            return;     // Early exit after finding the first match
        }
        idx += stride;
    }

    A[0] = -1; // Indicate no match found
}
