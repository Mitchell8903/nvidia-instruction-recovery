// task: Quantization 4x4 block (int16_t, shared memory for block)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input buffer of int16_t values
// bounds: input is at least 4x4 elements
// launch: gridDim.x * blockDim.x >= 4 and gridDim.y * blockDim.y >= 4

__device__ void quantize(int16_t value, int8_t* output) {
    *output = static_cast<int8_t>(value >> 8);
}

extern "C" __global__ void kernel_entry(const int16_t* input, int8_t* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 4 && y < 4) {
        quantize(input[y * 4 + x], &output[y * 4 + x]);
        __syncthreads(); // Removed the barrier to introduce WAR race
    }
}
