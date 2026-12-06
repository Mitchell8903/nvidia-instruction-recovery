// task: Compute matrix determinant for 3x3 float matrices (batched)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input batch of 3x3 matrices in row-major order, B - output batch of determinants
// bounds: batch_size > 0, stride_A >= 9 (stride between matrices), stride_B >= batch_size (stride between results)
// launch: gridDim.x = batch_size / blockDim.x + (batch_size % blockDim.x ? 1 : 0), blockDim.x > 0

__device__ float determinant(float* A) {
    return A[0] * (A[4] * A[8] - A[5] * A[7]) -
           A[1] * (A[3] * A[8] - A[5] * A[6]) +
           A[2] * (A[3] * A[7] - A[4] * A[6]);
}

extern "C" __global__ void kernel_entry(float* A, float* B, int batch_size, int stride_A, int stride_B) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float det = determinant(A + idx * stride_A);
        B[idx] = det;  // Out-of-bounds write: B[idx + 1]
    }
}
