// task: 1D forward Haar DWT on half data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data array
//         output: output data array
//         N: size of the input and output arrays (must be power of 2)
// bounds: input and output must have at least N/2 elements
// launch: gridDim.x * blockDim.x >= ceil(N/2), blockDim.x is power of 2

__device__ float haar_transform(float a, float b) {
    return 0.5f * (a + b);
}

__device__ float haar_inverse_transform(float a, float b) {
    return 0.5f * (a - b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int j = 2 * idx;
    output[idx] = haar_transform(input[j], input[j + 1]);
}
