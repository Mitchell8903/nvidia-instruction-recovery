// task: Apply a reactive lane change model (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_input: input data array [inputSize] - float
//         d_output: output data array [outputSize] - float
//         inputSize: size of the input array - int
//         outputSize: size of the output array - int
// bounds: inputSize and outputSize are positive integers
// launch: gridDim.x * blockDim.x = outputSize

__device__ float laneChangeModel(float input) {
    // Example reactive lane change model
    return sinf(input) * 0.5f + cosf(input) * 0.3f;
}

extern "C" __global__ void kernel_entry(const float* d_input, float* d_output, int inputSize, int outputSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < outputSize) {
        float inputVal = d_input[idx % inputSize]; // Wrap around index
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        d_output[idx] = laneChangeModel(inputVal);
    }
}
