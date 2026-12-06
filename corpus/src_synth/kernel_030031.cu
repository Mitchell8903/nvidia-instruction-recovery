// task: Filter a list of candidate edges using robust in-circle test (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: array of candidate edges, B: array to store filtered edges
// bounds: A and B must be at least as large as the number of edges.
// launch: grid size should match the number of edges, block size is 1 or any value that fits

extern "C" __global__ void kernel_entry(const double* A, double* B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        // Accessing elements of A and storing in B
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        B[idx] = A[idx];
    }
}
