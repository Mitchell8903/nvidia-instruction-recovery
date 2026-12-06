// task: Search `int` array for a specific bit in a bitset (parallel bit scan)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: int* - input array of integers, targetBit: int - the bit to search for
// bounds: input is at least 256 elements long
// launch: 256 threads per block

__device__ bool checkBit(int value, int bitIndex) {
    return (value & (1 << bitIndex)) != 0;
}

extern "C" __global__ void kernel_entry(int* input, int targetBit) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 256 && checkBit(input[index / 32], (index % 32))) {
        // Handle found bit
    }
}
