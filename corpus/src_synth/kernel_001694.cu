// task: Batched gather operation for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    int* indices,
    float* output,
    int batch_size,
    int num_elements) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size * num_elements) {
        const int batch_idx = idx / num_elements;
        const int element_idx = idx % num_elements;
        const int gather_idx = indices[idx];
        
        // Bounds check for gather_idx
        if (gather_idx >= 0 && gather_idx < num_elements) {
            output[idx] = input[batch_idx * num_elements + gather_idx];
        } else {
            output[idx] = 0.0f; // Default value or handle error
        }
        
        __syncthreads(); // Injected barrier
    }
}
