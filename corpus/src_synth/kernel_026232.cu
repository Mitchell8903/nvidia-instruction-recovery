// task: Calculate log-likelihood for sparse data with L1 regularization (float, using fast log-exp)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input data array (float)
//         labels: pointer to label array (int)
//         weights: pointer to weight array (float)
//         lambda: L1 regularization parameter (float)
//         N: number of elements in the dataset (int)
// bounds: data, labels, and weights must be properly allocated
// launch: 1D block with blockSize threads
extern "C" __global__ void kernel_entry(float* data, int* labels, float* weights, float lambda, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = data[idx];
    int y = labels[idx];
    float w = weights[y];

    __shared__ float shared_x[256];
    shared_x[threadIdx.x] = x;
    __syncthreads();

    float log_likelihood = -x * w + log(1.0f + exp(-x)) + lambda * fabs(w);
    weights[y] -= __shfl_xor_sync(0xFFFFFFFF, log_likelihood * shared_x[256], 1) / N; // Out-of-bounds read

    __syncthreads();
}
