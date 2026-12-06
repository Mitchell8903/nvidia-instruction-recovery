// task: ILU(0) forward substitution (double, CSR-like traversal)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ilu_values: double* - Values of the ILU(0) matrix in CSR format.
//         ilu_indices: int* - Indices of the ILU(0) matrix in CSR format.
//         ilu_indptr: int* - Indicators for row offsets in CSR format.
//         x: double* - Solution vector to be updated.
//         n: int - Number of rows/columns in the system.
// bounds: ilu_values, ilu_indices, ilu_indptr are valid arrays of size at least n+1.
// launch: 1 block with n threads
extern "C" __global__ void kernel_entry(const double* ilu_values, const int* ilu_indices, const int* ilu_indptr, double* x, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double sum = 0.0;
    for (int j = ilu_indptr[i]; j < ilu_indptr[i + 1]; ++j) {
        int k = ilu_indices[j];
        if (k == i) break; // Diagonal element
        sum += ilu_values[j] * x[k]; // Removed __syncthreads()
    }
    x[i] -= sum; // Moved write before read without synchronization
}
