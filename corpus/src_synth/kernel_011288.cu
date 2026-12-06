// task: Identify runs of identical int32 values for RLE pre-processing.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void encode_rle(int* input, char* output, const int length) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    // if (index >= length) return;  // Remove this line to introduce out-of-bounds read

    int count = 1;
    while (index + count < length && input[index] == input[index + count]) {  // Original line
        ++count;
    }

    output[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<char>(count);
}

extern "C" __global__ void kernel_entry(int* input, char* output, const int length) {
    encode_rle(input, output, length);
}
