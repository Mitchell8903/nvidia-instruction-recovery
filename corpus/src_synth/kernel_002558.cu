// task: Perform batched 1D IFFT for float2, with each batch element processed by a cooperative group of threads
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* in_data, float2* out_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    // if (idx >= gridDim.x * blockDim.x) {
    //     return;
    // }
    
    // Load data from global memory to shared memory
    __shared__ float2 s_in[1];
    s_in[threadIdx.x] = in_data[idx];
    __syncthreads();
    
    // Perform IFFT on the loaded data
    // This is a simplified example, actual IFFT computation would be more complex
    float2 result;
    // Example: simply copying the input to output for demonstration
    result = s_in[threadIdx.x];
    
    // Write back to global memory with out-of-bounds write
    out_data[idx + 1] = result; // oob_write vulnerability
}
