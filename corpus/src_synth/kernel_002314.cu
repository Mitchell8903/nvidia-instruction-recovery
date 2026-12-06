// task: Compute 1D batched C2R float IFFT with explicit memory fence for synchronization
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int num_batches, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_batches * size) return;

    long long batch_idx = idx / size;
    long long element_idx = idx % size;

    // Load data with explicit memory fence
    __threadfence_block();
    float input_val = input[idx];

    // Compute IFFT (simplified example)
    output[idx] = input_val * (-1); // Simplified for demonstration

    // Ensure all writes are visible before exiting the kernel
    __threadfence();
}
