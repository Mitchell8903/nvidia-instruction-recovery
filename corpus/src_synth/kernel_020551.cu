// task: Batched SVD for multiple small matrices, single precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   matrices: input matrices in row-major order, each of size n x n
// bounds: matrices is a pointer to float arrays, each of size n*n, n >= 1
// launch: gridDim.x * blockDim.x == batch_size

extern "C" __global__ void kernel_entry(float* matrices, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    // Access matrix at position idx
    float* mat = matrices + idx * n;

    // Perform SVD on the matrix
    // This is a simplified version and assumes matrices are already in row-major order
    // and are small enough to be handled by the kernel.
    // Actual SVD implementation would require more complex operations and shared memory.

    float value = mat[0];  // Read value from matrix

    __syncthreads();  // Missing barrier here allows race condition

    mat[0] = value + 1.0f;  // Write back to the same location
}
