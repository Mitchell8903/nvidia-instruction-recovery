// task: MoM generate moment method basis functions (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_moments(float* data, int num_elements) {
    float sum = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        sum += data[i];
    }
    return sum / num_elements;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_moments, int num_elements) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= num_elements) {
        return;
    }

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    float moment = calculate_moments(input_data + index, num_elements - index);
    output_moments[index] = moment;

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
}
