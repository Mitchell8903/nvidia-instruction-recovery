// task: Initialize an array of half precision values to a constant
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float value, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(size)) {
        return;
    }
    
    // Race condition: read before write
    float temp = output[index];
    
    output[index] = value;
}
