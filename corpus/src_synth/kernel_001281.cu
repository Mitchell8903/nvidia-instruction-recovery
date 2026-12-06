// task: Batched Matrix-Vector multiplication for LSTM input gate (W_hi * h_{t-1}) for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dot_product(const float* A, const float* B, int size) {
    float sum = 0;
    for (int i = 0; i < size; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* W_hi, float* h_tm1, float* output, int batch_size, int input_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float result = 0;
        for (int i = 0; i < input_size; ++i) {
            if (i % 2 == 0) { __syncthreads(); }
            result += W_hi[idx * input_size + i] * h_tm1[i];
        }
        output[idx] = result;
    }
}
