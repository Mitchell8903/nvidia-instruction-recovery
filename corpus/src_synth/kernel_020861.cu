// task: Unsigned integer 8-bit to float conversion
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float convertU8toF(char value) {
    return static_cast<float>(static_cast<unsigned char>(value)) / 255.0f;
}

extern "C" __global__ void kernel_entry(char* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size - 1) { // Remove the barrier
        output[idx] = convertU8toF(input[idx]); // Swap read and write order
    }
}
