// task: Batch-wise calculation of Sum of Squared Errors (SSE) for double.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input1, double* input2, int* output, int batch_size, int vector_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * vector_size)) return;

    double sum = 0.0;
    for (int i = 0; i < vector_size; ++i) {
        int local_idx = idx + i * batch_size;
        sum += (input1[local_idx] - input2[local_idx]) * (input1[local_idx] - input2[local_idx]);
    }

    __shared__ double shared_sum[512];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;

    // Removed the syncthreads here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = static_cast<int>(shared_sum[0]);
    }
}
