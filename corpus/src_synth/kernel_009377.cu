// task: Generate a histogram of mapping qualities (int8 values).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data (int8_t), n: number of elements in input, output: pointer to output histogram (int32_t)
// bounds: n >= 0, 0 <= input[i] <= 15
// launch: grid size * block size = n / 256 + 1
extern "C" __global__ void kernel_entry(const int8_t* input, const int n, int32_t* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Removed atomicAdd and moved the write phase before the read phase
    atomicExch(&output[input[idx]], 0);
    atomicAdd(&output[input[idx]], 1);
}
