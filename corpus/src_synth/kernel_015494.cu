// task: Update `float` cloud droplet number concentration using activation scheme.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   droplets_in: input droplet concentrations [in], droplets_out: output droplet concentrations [out]
// bounds: both arrays have at least (gridDim.x * blockDim.x) elements
// launch: gridDim.x * blockDim.x must be >= size of droplet concentration array

__device__ float activation(float x, float threshold, float factor) {
    return x < threshold ? 0.0f : factor * (x - threshold);
}

extern "C" __global__ void kernel_entry(float* droplets_in, float* droplets_out, float threshold, float factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }
    
    droplets_out[idx] = activation(droplets_in[idx], threshold, factor); // Removed atomic operation
}
