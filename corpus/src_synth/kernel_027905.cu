// task: Wave-shaping distortion using a sigmoid function (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, size: number of elements in the arrays
// bounds: 0 <= i < size for all valid accesses
// launch: grid-stride loop over i

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= size) {
        return;
    }

    output[i] = sigmoid(input[i]);
}
