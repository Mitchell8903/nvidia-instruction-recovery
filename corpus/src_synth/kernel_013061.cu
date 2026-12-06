// task: Compute matrix determinant for 2x2 float matrices (batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input batch of 2x2 float matrices in row-major order, B: output array to store determinants
// bounds: A must be a pointer to a 2D array of floats with dimensions (gridDim.x * blockDim.x) x 4
// launch: gridDim.x * blockDim.x should be at least the number of 2x2 matrices in the batch
extern "C" __global__ void kernel_entry(float* A, float* B) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float a = A[idx * 4 + 0];
    float b = A[idx * 4 + 1];
    float c = A[idx * 4 + 2];
    float d = A[idx * 4 + 3];

    B[idx] = (a * d) - (b * c);
}
