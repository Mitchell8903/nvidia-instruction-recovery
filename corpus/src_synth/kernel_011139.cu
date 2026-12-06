// task: Compress a sparse bitmap into Run-Length Encoded (RLE) format.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input bitmap, output: pointer to output RLE buffer, size: size of the input bitmap in bits
// bounds: 0 <= index < size
// launch: grid-stride loop required

__device__ void encode_rle(char* __restrict__ input, char* __restrict__ output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (input[idx] == 0) {
        output[idx] = 0;
    } else {
        int count = 1;
        while (idx + count <= size && input[idx + count] == 1) { // Change '<' to '<='
            ++count;
        }
        output[idx] = count;
        idx += count - 1;
    }

    __syncthreads();
}

extern "C" __global__ void kernel_entry(char* __restrict__ input, char* __restrict__ output, int size) {
    encode_rle(input + blockIdx.x * blockDim.x * sizeof(char), output + blockIdx.x * blockDim.x * sizeof(char), size);
}
