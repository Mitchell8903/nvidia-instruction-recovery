// task: Evaluate int fitness by comparing to a target bitstring using XOR.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   fitness_data: input data for fitness evaluation (int)
//         target_bits: target bitstring (char)
// bounds: fitness_data size is gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must match the length of target_bits
extern "C" __global__ void kernel_entry(int* fitness_data, const char* target_bits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(target_bits)) { // bounds check
        int bit = fitness_data[idx];
        char target_bit = target_bits[idx];
        int distance = __popc(bit ^ (target_bit << 24));
        fitness_data[idx] = distance; // WAW race introduced here
    }
}
