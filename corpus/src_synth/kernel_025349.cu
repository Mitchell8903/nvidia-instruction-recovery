// task: Precompute Gram matrix entries for linear kernel (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   X - input data of shape [N, D] as float*
//        Y - input data of shape [M, D] as float*
//        G - output Gram matrix of shape [N, M] as float*
// bounds: N and M are positive integers; D is the dimensionality
// launch: 1D block with blockDim.x threads, gridDim.x blocks for N

extern "C" __global__ void kernel_entry(const float* X, const float* Y, float* G, int N, int M, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    // if (i >= N) return;

    float sum = 0.0f;
    for (int j = 0; j < D; ++j) {
        float diff = X[i*D + j] - Y[j];
        sum += diff * diff;
    }
    // Shift the write index by +1
    G[(i+1)*M + blockIdx.x] = sum;
}
