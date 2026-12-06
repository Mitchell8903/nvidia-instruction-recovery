// task: Sparse matrix in-place element-wise square (CSR, float, A = A .* A)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int num_rows - number of rows in the sparse matrix
// bounds: num_rows > 0
// launch: grid-stride loop over rows; block size determines row parallelism
extern "C" __global__ void kernel_entry(int num_rows, float* A_values) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= num_rows) {
        return;
    }

    // Calculate the start and end of the non-zero elements in the current row
    int start_index = __ldg(&A_values[2 * row]);
    int end_index = __ldg(&A_values[2 * row + 1]);

    for (int j = start_index; j < end_index; ++j) {
        A_values[j] *= A_values[j]; // Non-atomic write instead of atomicAdd
    }
}
