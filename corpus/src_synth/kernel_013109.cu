// task: Vector cast float to uint16
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float_values - input array of floats
// bounds: float_values is a valid pointer; num_elements > 0
// launch: any valid grid/block config for num_elements

extern "C" __global__ void kernel_entry(float* float_values, unsigned short* uint16_values, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Remove the synchronization barrier here
        __syncthreads(); 
        uint16_values[idx] = static_cast<unsigned short>(float_values[idx]);
    }
}
