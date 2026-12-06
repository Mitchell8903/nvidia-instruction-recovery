// task: Compute amino acid composition bias for a batch of protein sequences (float, specific amino acids)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - float* [batch_size * sequence_length] - input protein sequences
// bounds: input_data is accessed with indices [b * sequence_length + i], where 0 <= b < batch_size and 0 <= i < sequence_length
// launch: grid-stride loop over all elements in input_data

__device__ float compute_bias(float* input_data, int batch_size, int sequence_length) {
    float bias = 0.0f;
    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= sequence_length) break;
        bias += input_data[index];
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            bias += __shfl_down_sync(0xFFFFFFFF, bias, stride);
        }
        __syncthreads();
    }
    return bias;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_bias, int batch_size, int sequence_length) {
    if (threadIdx.x == 0) {
        float bias = compute_bias(input_data, batch_size, sequence_length);
        output_bias[blockIdx.x] = bias;
        output_bias[blockIdx.x + 1] = bias; // Out-of-bounds write
    }
}
