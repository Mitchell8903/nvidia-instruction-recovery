// task: Concatenate feature matrices (X_train, X_test) into a single matrix for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   X_train (input matrix), X_test (input matrix), output (output matrix)
// bounds: X_train and X_test must have the same number of columns. output must be large enough to hold both matrices.
// launch: grid-stride loop, block size does not affect correctness
extern "C" __global__ void kernel_entry(float* X_train, float* X_test, float* output, int rows_train, int rows_test, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    output[idx] = X_train[idx];  // Removed conditional guard
    output[idx] = X_test[idx - rows_train];  // Removed conditional guard
}
