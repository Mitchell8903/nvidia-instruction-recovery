// task: Float 1D Nearest Neighbor Interpolation
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of floats, size: size of input array, output: output array of floats, index: index for interpolation, weight0: weight for first value, weight1: weight for second value
// bounds: size >= 2, index + 1 < size
// launch: grid-stride loop with block size 256

__device__ float interpolate(float v0, float v1, float w0, float w1) {
    return w0 * v0 + w1 * v1;
}

extern "C" __global__ void kernel_entry(const float* input, int size, float* output, int index, float weight0, float weight1) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + blockIdx.y * blockDim.y * blockDim.x;
    
    if (idx < 256 * gridDim.y && idx < size - 1) {
        output[idx] = interpolate(input[index], input[index + 1], weight0, weight1);
    }
}
