// task: Compute a sparse matrix-dense vector product for feature ranking (float, CSR)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to the values array of the CSR matrix (float*), 
//         indices - pointer to the inner index array of the CSR matrix (int*),
//         indptr - pointer to the outer index array of the CSR matrix (int*),
//         x - pointer to the dense vector (float*),
//         y - pointer to the output vector (float*)
// bounds: data, indices, and x must be non-null. gridDim.x * blockDim.x threads.
// launch: Each thread computes one element of the output vector.

extern "C" __global__ void kernel_entry(float* data, int* indices, int* indptr, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= indptr[gridDim.x]) return;

    float sum = 0.0f;
    for (int col_idx = indptr[row]; col_idx < indptr[row + 1]; ++col_idx) {
        sum += data[col_idx] * x[indices[col_idx]];
    }
    // Inject WAW race by removing the atomicAdd and writing directly
    y[row] = sum; // WAW race here
}
