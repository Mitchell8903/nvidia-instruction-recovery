// task: General: Compute sum of squares of elements in a float array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - input float array, output_sum - pointer to output sum, length - number of elements
// bounds: length > 0
// launch: gridDim.x * blockDim.x >= length

extern "C" __global__ void kernel_entry(float* input_data, float* output_sum, int length) {
    extern __shared__ float shared_sum[];

    const int tid = threadIdx.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= length) {  // Remove bounds guard
        shared_sum[tid] = input_data[idx] * input_data[idx];  // Shift read index by +1
    } else {
        shared_sum[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output_sum, shared_sum[0]);
    }
}
