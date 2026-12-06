// task: Calculate 3D instantaneous attenuation attribute, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: (float*) - Input data array
// bounds: gridDim.x * blockDim.x * blockDim.y * blockDim.z <= size of input_data
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* input_data) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_data[0]) return; // Bounds check

    float attenuation = input_data[index];
    __syncthreads(); // Missing barrier
    input_data[index] = attenuation * 0.5f; // Simulate attenuation
}
