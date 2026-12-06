// task: Convert a sparse state vector to a dense representation (complex<double>, scatter operation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* sparse_indices, char* sparse_values, double* dense_output, int num_non_zero) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_non_zero) {
        long long i = sparse_indices[index];
        double value = static_cast<double>(sparse_values[index]);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        dense_output[i] = value;
    }
}
