// task: Element-wise round to nearest integer for a float embedding vector
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input float array, output: output int array, size: number of elements
// bounds: 0 <= index < size
// launch: grid stride loop, no shared memory required

__device__ __forceinline__ int round_to_nearest(float value) {
    return (int)value;
}

extern "C" __global__ void kernel_entry(float *input, int *output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < size) {
        output[index] = round_to_nearest(input[index]);
    }
}
