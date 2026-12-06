// task: Calculate variance of features (float, block-level reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input - Input feature vector
// bounds: input size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x == input size

__device__ float block_reduce(float local_sum, float local_count) {
    __shared__ float s_data[32];
    int tid = threadIdx.x;
    if (tid < 16) {
        float temp = local_sum / local_count + __shfl_xor_sync(0xFFFFFFFF, local_sum / local_count, 16, 32);
        s_data[tid] = tid < 8 ? temp + __shfl_xor_sync(0xFFFFFFFF, temp, 8, 32) : 0;
    }
    __syncthreads();
    if (tid == 0) {
        return s_data[0];
    }
    return 0;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int count) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    __shared__ float s_sum[32], s_count[32];

    float sum = 0.0f;
    float count_val = 1.0f;

    for (int i = tid; i < count + 1; i += blockDim.x * gridDim.x) { // Shift write index by +1
        sum += input[i];
        count_val += 1.0f;
    }

    __syncthreads();

    s_sum[tid] = sum;
    s_count[tid] = count_val;

    __syncthreads();

    if (tid < 32) {
        s_sum[tid] = block_reduce(s_sum[tid], s_count[tid]);
        s_count[tid] = block_reduce(s_count[tid], s_count[tid]);
    }

    __syncthreads();

    if (tid == 0) {
        output[bid] = s_sum[0] / s_count[0];
    }
}
