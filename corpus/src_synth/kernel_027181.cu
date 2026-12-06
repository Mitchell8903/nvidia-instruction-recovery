// task: Compute `float` average energy of DWT sub-bands for adaptive watermarking.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data (input float data), num_elements (number of elements in input_data)
// bounds: input_data is non-null, num_elements > 0
// launch: block_size * grid_size >= num_elements, with grid_size > 1 for parallel reduction

__device__ __forceinline__ float average(float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i];
    }
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    // Removed __syncthreads()
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }
    return shared_sum[0] / n;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_elements) {
    if (blockIdx.x * blockDim.x >= num_elements) return;
    float local_avg = average(input_data + blockIdx.x * blockDim.x, min(blockDim.x, num_elements - blockIdx.x * blockDim.x));
    atomicAdd(output_data, local_avg);
}
