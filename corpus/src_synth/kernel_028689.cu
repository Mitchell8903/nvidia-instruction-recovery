// task: Perform float to integer conversion (round to nearest) for a float embedding vector
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input embedding vector of floats, output: output embedding vector of ints
// bounds: none
// launch: grid-stride loop over elements
extern "C" __global__ void kernel_entry(float* input, int* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        float value = input[index];
        output[index] = static_cast<int>(roundf(value));
    }
}
