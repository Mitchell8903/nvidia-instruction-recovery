// task: Pad a float embedding sequence with zeros to a fixed length
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input float array of variable length
//         output: Pointer to output float array of fixed length
//         in_len: Length of input array (up to 1024)
//         out_len: Fixed length to pad the input array (at least 1024)
// bounds: input array is no longer than 1024 elements, out_len >= in_len
// launch: Grid stride loop with block size 512 and min 1 block

extern "C" __global__ void kernel_entry(float* input, float* output, int in_len, int out_len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(out_len)) {
        if (idx >= static_cast<long long>(in_len)) { // Removed __syncthreads() here
            output[idx] = 0.0f;
        }
        if (idx < static_cast<long long>(in_len)) {
            output[idx] = input[idx];
        }
    }
}
