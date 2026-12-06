// task: Calculate sample mean of floats using atomics and uniform samples.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data: input data array
// bounds: gridDim.x * blockDim.x >= num_elements, 0 <= idx < num_elements
// launch: (num_elements + blockDim.x - 1) / blockDim.x blocks of size blockDim.x

extern "C" __global__ void kernel_entry(float* data) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sample = data[idx];
    // Removed __syncthreads()
    atomicAdd(&data[0], sample);
}
