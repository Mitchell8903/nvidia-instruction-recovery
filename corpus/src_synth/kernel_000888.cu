// task: Softmax activation, float32, using shared memory for reduction.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ float fast_exp(float x) {
    return expf(x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int num_elements) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= num_elements) {  // Change: remove bounds check
        shared[tid] = fast_exp(input[idx]);  // Change: shift read index by +1
    } else {
        shared[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = shared[0];
        for (int i = blockIdx.x * blockDim.x; i < num_elements; ++i) {
            output[i] = fast_exp(input[i]) / sum;
        }
    }
}
