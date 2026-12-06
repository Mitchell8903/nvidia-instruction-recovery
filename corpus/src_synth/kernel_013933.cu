// task: Int16 1D Direct Convolution with accumulation in Int32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array of Int16, filter: filter array of Int16, output: output array of Int32, inSize: size of the input array, filterSize: size of the filter array
// bounds: 0 <= i < inSize, 0 <= j < filterSize
// launch: gridDim.x * blockDim.x = ceil(inSize / filterSize)

extern "C" __global__ void kernel_entry(const short* input, const short* filter, int* output, int inSize, int filterSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inSize - filterSize + 1) return;

    int32_t sum = 0;
    for (int j = 0; j <= filterSize; ++j) { // Out-of-bounds read here
        sum += static_cast<int32_t>(input[idx + j]) * filter[j];
    }
    output[idx] = sum;
}
