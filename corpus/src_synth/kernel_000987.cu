// task: Repeat tensor elements along a dimension, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floats, output: Output array of floats, count: Number of elements in the input and output arrays, repeat: Number of times to repeat each element along the specified dimension.
// bounds: input and output arrays must be non-null; count and repeat must be positive
// launch: gridDim.x * blockDim.x >= count
extern "C" __global__ void kernel_entry(float* input, float* output, int count, int repeat) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[0] = input[idx % count]; // Removed conditional guard to allow multiple threads to write to the same address
    }
}
