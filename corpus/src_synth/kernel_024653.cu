// task: Compute covariance matrix for float feature data (X^T X / N).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   X - input feature data [N x D]
// bounds: N > 0, D > 0
// launch: 1 block with grid-stride loop over features

__device__ float dot_product(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* X, float* output, int N, int D) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= N) {
        return;
    }

    float row_sum = 0.0f;
    for (int i = 0; i <= N; ++i) { // Out-of-bounds write here
        row_sum += X[index * D + i];
    }
    output[index] = row_sum / N;
}
