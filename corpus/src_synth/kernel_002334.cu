// task: Compute 1D batched C2R float IFFT with output data transpose after processing
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data -> input complex numbers (float), out_data -> output real numbers (float)
// bounds: in_data size is grid_size * block_size, out_data size is grid_size * block_size
// launch: grid_size * block_size must be a power of 2

extern "C" __global__ void kernel_entry(float* in_data, float* out_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Compute IFFT for each element
    // This is a simplified example; actual IFFT computation would be more complex
    out_data[idx + 1] = in_data[idx];  // Vulnerable line: out_of_bounds write

    __syncthreads();
}
