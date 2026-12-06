// task: Quantize float vector to signed int16 vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input float array, output: pointer to output int16 array, size: number of elements in arrays
// bounds: input and output pointers are valid, size > 0
// launch: grid-stride loop over size, block size can be 256 or more

extern "C" __global__ void kernel_entry(float* input, short* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = static_cast<short>(input[idx]);
    }
}
