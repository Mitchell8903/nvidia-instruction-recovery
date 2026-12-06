// task: Evaluate exponential regression model (y = A * exp(Bx)) for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data, expected to be in shared memory
//        output_data - pointer to the output data, expected to be in global memory
// bounds: gridDim.x * blockDim.x = number of elements in input_data
// launch: kernel is launched with one block containing exactly as many threads as there are elements
extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float x = input_data[idx];
        float A = 1.0f; // Assume A is a constant
        float B = 0.5f; // Assume B is a constant
        output_data[idx] = A * exp(B * x);
    }
}
