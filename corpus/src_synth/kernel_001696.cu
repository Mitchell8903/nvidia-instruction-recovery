// task: Batched scatter operation for float32 (atomic update)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const int* indices,
    const float* values,
    int num_elements,
    int batch_size,
    int num_values)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        int batch_idx = idx / num_values;
        int value_idx = idx % num_values;
        
        int global_index = indices[idx] * num_values + value_idx;
        
        atomicAdd(&output[global_index], values[idx]);  // Remove __syncthreads() here
    }
}
