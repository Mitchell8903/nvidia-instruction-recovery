// task: Compute binary cross-entropy loss for logistic regression (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pred: predicted probabilities (logits) [batch_size]
// bounds: batch_size > 0
// launch: grid-stride loop, one thread per element

__device__ double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

extern "C" __global__ void kernel_entry(double* pred, double* labels, int* loss, double* result, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        double p = sigmoid(pred[idx]);
        double l = labels[idx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // divergent_thread vulnerability
        result[idx] = -(l * log(p) + (1 - l) * log(1 - p));
    }
}
