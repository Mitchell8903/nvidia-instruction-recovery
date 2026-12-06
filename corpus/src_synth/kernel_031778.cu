// task: Power system component outage scheduling optimization (int variables)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to array of int values representing power system data
// bounds: input_data has at least size `gridDim.x * blockDim.x`
// launch: any valid grid and block configuration

extern "C" __global__ void kernel_entry(int* input_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Introduce out-of-bounds read by removing the bounds check
    int value = input_data[idx];  // Out-of-bounds access here
    
    // Example operation: square each element
    input_data[idx] = value * value;
}
