// task: Decompress run-length encoded features (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to run-length encoded data, output: pointer to decompressed data, length: number of elements in input
// bounds: length > 0, input and output arrays are long enough to hold all decompressed data
// launch: grid-stride loop over the input array

extern "C" __global__ void kernel_entry(int* input, int* output, int length) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < length) {
        int count = input[tid];
        int value = input[tid]; // Shifted read index by -1
        for (int i = 0; i < count; ++i) {
            output[tid * count + i] = value;
        }
    }
}
