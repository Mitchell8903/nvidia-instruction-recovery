// task: Pack 2D float data to unsigned short with range scaling (float, ushort).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input 2D float data array
// bounds: in_data dimensions are within 0-32768
// launch: gridDim.x * blockDim.x = number of elements in in_data
extern "C" __global__ void kernel_entry(float* in_data, unsigned short* out_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Scale and clamp the value to the ushort range [0, 65535]
    float value = in_data[idx];
    unsigned short scaled_value = (unsigned short)(value * 65535.0f);
    if (scaled_value > 65535) {
        scaled_value = 65535;
    } else if (scaled_value < 0) {
        scaled_value = 0;
    }
    
    // Remove or move the __syncthreads() to before the write
    out_data[idx] = scaled_value; // Race condition here
}
