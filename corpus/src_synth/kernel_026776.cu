// task: Binarize 8x8 float difference matrix based on a user-defined fixed threshold for dHash
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   diff_matrix[64]: Input 8x8 difference matrix, float values.
// bounds: diff_matrix is a 64-element array, each element is a float.
// launch: gridDim.x * blockDim.x >= 64

extern "C" __global__ void kernel_entry(float* diff_matrix) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= 64) { // Out-of-bounds write vulnerability
        diff_matrix[idx] = diff_matrix[idx] > 0.5f ? 1.0f : -1.0f;
    }
}
