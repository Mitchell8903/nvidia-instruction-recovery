// task: Compute the square root of a density matrix (complex<double>, matrix function, eigenvalues)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_matrix, double* d_result, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size * size) return;

    const long long row = idx / size;
    const long long col = idx % size;

    __shared__ double shared_matrix[16][16];
    // oob_read vulnerability
    shared_matrix[row][col] = d_matrix[idx + 1];  // Shift read index by +1
    __syncthreads();

    // Perform the square root operation here
    // This is a simplified example, actual implementation may vary
    double result = sqrt(shared_matrix[row][col]);
    d_result[idx] = result;
}
