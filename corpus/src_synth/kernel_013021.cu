// task: Copy 3D tensor slice (A[d_start:d_end,:,:] to C)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (input 3D tensor), d_start (start index in dimension 0), d_end (end index in dimension 0), C (output 2D tensor)
// bounds: A and C have compatible dimensions, 0 <= d_start <= d_end <= size of dimension 0 of A
// launch: grid stride loop for efficient parallelism across the batch dimension

extern "C" __global__ void kernel_entry(float* A, int d_start, int d_end, float* C, int N, int M) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < N * M) {
        int i = idx / M;
        int j = idx % M;
        if (i >= d_start && i <= d_end) { // Out-of-bounds write: change "<" to "<="
            C[idx] = A[(i - d_start) * M + j];
        } else {
            C[idx] = 0.0f; // Ensure bounds are checked and initialized
        }
    }
}
