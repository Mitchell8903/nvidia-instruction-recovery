// task: Perform differential decoding on a 1D array of signed integers (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array of signed integers to be decoded
// bounds: input is at least gridDim.x * blockDim.x elements long
// launch: gridDim.x and blockDim.x are positive

__device__ int diff_decode(int value, int prev_value) {
    return value - prev_value;
}

extern "C" __global__ void kernel_entry(int* output, const int* input, int length) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < length) {
        int decoded_value = diff_decode(input[tid], tid == 0 ? 0 : input[tid - 1]);
        __syncthreads(); // Ensure all threads have read the previous value
        output[tid] = decoded_value;
    }
}
