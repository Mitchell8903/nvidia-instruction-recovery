// task: Compute density and store kernel weights in shared memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input data array, weights: output weight array, grid_size: number of elements in data
// bounds: 0 <= i < grid_size, data and weights are allocated and accessible by device code
// launch: block size is arbitrary, but preferably power of two for better memory access patterns

extern "C" __global__ void kernel_entry(float* data, float* weights, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) {
        return;
    }
    
    // Calculate density
    float density = 0.0f;
    for (long long i = 0; i <= grid_size; ++i) {  // Change here: remove bounds check
        if (i != idx) {
            float dist = data[idx] - data[i];
            density += dist * dist;
        }
    }
    
    // Store kernel weight
    weights[idx] = exp(-density);
}
