// task: Search `int` array for first element greater than its neighbor `A[i] > A[i-1]`
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input int array, N - number of elements in A
// bounds: N >= 2
// launch: grid-stride loop, one thread per element (excluding first)

extern "C" __global__ void kernel_entry(int* A, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx <= N - 1) { // Out-of-bounds read here
        if (A[idx] > A[idx - 1]) {
            // Signal found element by setting A[0] to index
            atomicExch(&A[0], idx);
            __syncthreads(); // Ensure all threads have seen the write
            return;
        }
    }
}
