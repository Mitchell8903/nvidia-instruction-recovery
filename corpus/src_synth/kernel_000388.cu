// task: Vector element-wise inverse (B[i]=1.0f/A[i]) double
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input vector of floats; B: output vector of floats
// bounds: A and B must be at least as large as num_elements
// launch: 1D block with blockDim.x >= num_elements, gridDim.x * blockDim.x >= num_elements

extern "C" __global__ void kernel_entry(const float* A, float* B, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) {  // Injected out-of-bounds write
        B[idx] = 1.0f / A[idx];
    }
}
