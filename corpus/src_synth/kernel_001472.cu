// task: Batched scatter-add for gradient updates with mask (float32 vector to int index).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input data array, mask - index mask array, grad - gradient update array, size - number of elements, stride - stride between elements
// bounds: 0 <= idx < size for all indices
// launch: (size + block_size - 1) / block_size

extern "C" __global__ void kernel_entry(float* data, int* mask, float* grad, int size, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const int element_index = idx * stride;
    const int index_to_update = mask[element_index];
    const float value_to_add = grad[element_index];

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = 0.0f;
    // Removed __syncthreads() here to introduce the WAR race
    if (index_to_update >= 0 && index_to_update < size) {
        atomicAdd(&data[index_to_update], value_to_add);
    }
}
