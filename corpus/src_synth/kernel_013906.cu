// task: Float 1D Slant Transform
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* input_data - input data array
// bounds: gridDim.x * blockDim.x == length of input_data
// launch: kernel must be launched with exactly one block and enough threads to cover all elements in input_data

extern "C" __global__ void kernel_entry(float* input_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    // Remove the synchronization barrier
    float value = input_data[idx];
    
    // Swap the order of read and write that are only safe when separated by a barrier
    const float SLANT_FACTOR = 1.5f;
    input_data[idx] = value * SLANT_FACTOR;
}
