// task: Pad variable length sequences with a specific value (e.g., -1) for int.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void pad_sequence(int* input, int N, int* output, int M, int pad_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Introduce out-of-bounds READ by changing '<' to '<='
        output[idx] = input[idx];
    } else {
        output[idx] = pad_value;
    }
}

extern "C" __global__ void kernel_entry(int* input, int N, int* output, int M, int pad_value) {
    pad_sequence(input, N, output, M, pad_value);
}
