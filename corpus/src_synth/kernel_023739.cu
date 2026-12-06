// task: 3D FEM hexahedral element stiffness matrix assembly (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_ptr - pointer to input and output arrays
// bounds: n - size of the input/output array, must be a multiple of 8
// launch: at least 1 block per 64 elements in x dimension

__device__ void stiffness_matrix_assemble(float *data_ptr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check
    const int max_idx = n - 1;
    if (idx > max_idx) return;

    // Example operation: compute a simple sum for demonstration
    float value = data_ptr[idx];
    for (int i = 1; i <= 8; ++i) {  // Injected oob_read vulnerability here
        long long offset = idx + i * (n / 8);
        if (offset > max_idx) break;
        value += data_ptr[offset];
    }

    data_ptr[idx] = value;
}

extern "C" __global__ void kernel_entry(float *data_ptr, int n) {
    stiffness_matrix_assemble(data_ptr, n);
}
