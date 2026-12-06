// task: MLEM update, float, with spatially varying resolution recovery
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input data array, size: number of elements, weights: weight array, res_factor: resolution factor array
// bounds: size > 0, weights and res_factor are of length size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* data, float* weights, float* res_factor, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Change from < to <=
        float weight = weights[idx];
        float res_factor_val = res_factor[idx]; // Out-of-bounds read here
        
        // Apply spatially varying resolution recovery
        data[idx] += weight * res_factor_val; // Out-of-bounds write here
    }
}
