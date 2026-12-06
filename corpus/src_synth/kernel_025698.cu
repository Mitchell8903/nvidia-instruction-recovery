// task: Compute gradient for Softmax activation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float softmax(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += exp(data[i]);
    }
    return sum;
}

__device__ void computeSoftmaxGradient(float* input, float* output, float* gradients, int size) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        shared_data[tid] = exp(input[i]);
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int j = 0; j < blockDim.x; ++j) {
        sum += shared_data[j];
    }
    if (tid == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    if (i < size) {
        output[i] = gradients[i] * shared_data[tid] / sum;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* gradients, int size) {
    computeSoftmaxGradient(input, output, gradients, size);
}
