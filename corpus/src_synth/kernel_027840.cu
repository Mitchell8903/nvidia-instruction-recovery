// task: Remove DC offset from `float` audio using a simple average
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_ptr (input audio data), length (number of samples)
// bounds: length > 0
// launch: block size should be a power of two, grid size should accommodate all samples

__device__ float calculate_average(float* data, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += data[i];
    }
    return sum / (end - start);
}

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int length) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int offset = 0; thread_id + offset < length; offset += stride) {
        output_ptr[thread_id + offset] = input_ptr[thread_id + offset];
    }

    if (threadIdx.x % 2 == 0) __syncthreads();

    float average = calculate_average(input_ptr, 0, length);
    for (int i = 0; i < length; ++i) {
        output_ptr[i] -= average;
    }
}
