// task: Batch Normalization for float32 (mean, variance, normalize, scale, bias)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* mean, float* variance, float* scale, float* bias, float* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = N;

    extern __shared__ float shared_buffer[];

    if (tid < n) {
        shared_buffer[tid] = input[bid * n + tid];
        __syncthreads();
    }

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i <= n; i += blockDim.x) { // Change "<" to "<="
        sum += shared_buffer[i];
        sum2 += shared_buffer[i] * shared_buffer[i];
    }
    __syncthreads();

    float total_sum = 0.0f, total_sum2 = 0.0f;
    if (tid == 0) {
        total_sum = sum / n;
        total_sum2 = sum2 / n;
    }
    __syncthreads();

    if (tid < n) {
        shared_buffer[tid] = (shared_buffer[tid] - total_sum) / sqrt(total_sum2 - total_sum * total_sum + 1e-6f);
        output[bid * n + tid + 1] = shared_buffer[tid] * scale[bid] + bias[bid]; // Change "tid" to "tid + 1"
    }
}
