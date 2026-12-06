// task: Build a sparse adjacency matrix for vertices (CSR, float weights)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_degree: pointer to array of vertex degrees
// bounds: in_degree must be valid for all grid indices
// launch: 1D block with blockDim.x threads and a variable grid size

extern "C" __global__ void kernel_entry(const int* in_degree, float* out_row_ptr, float* out_col_idx, float* out_data) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < gridDim.x * blockDim.x) {
        for (int j = 0; j <= in_degree[i]; ++j) { // Change to out-of-bounds read
            // Bounds check and access to shared memory
            long long row_idx = __ldg(&out_row_ptr[i]);
            out_col_idx[row_idx + j] = static_cast<float>(i);
            out_data[row_idx + j] = __ldg(&in_degree[i]); // Assuming weights are stored in degrees for simplicity
        }
    }
}
