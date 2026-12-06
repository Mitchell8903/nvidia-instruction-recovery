// task: Bit-vector OR operation for genomic regions (unions).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* bit_vector1, char* bit_vector2, char* result_bit_vector, int num_bits) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_idx = static_cast<long long>(idx) * 8;

    if (global_idx >= num_bits) return;

    char vec1 = bit_vector1[idx];
    char vec2 = bit_vector2[idx];

    __syncthreads(); // Remove this barrier to introduce the WAR race

    char result = vec1 | vec2;
    result_bit_vector[idx] = result;
}
