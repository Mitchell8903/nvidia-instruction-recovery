// task: Form Jacobian matrix for PnP reprojection error (float, dense).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T1 - pointer to input matrix (3x4)
// bounds: T1 must be a valid 3x4 matrix in global memory
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(float* T1) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 3 && col < 4) {
        // Perform operation on element at (row, col)
        float value = T1[row * 4 + col];
        // Example: Compute a simple transformation
        if (threadIdx.x % 2 == 0) {
            T1[row * 4 + col] = value * 2.0f;
            __syncthreads();
        }
    }
}
