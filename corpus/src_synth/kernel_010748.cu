// task: Generate Sobol sequence points (float, quasi-Monte Carlo)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define BITS_PER_FLOAT (32)

__device__ float sobol_bitwise(int index) {
    __shared__ unsigned int s_index;
    
    if (threadIdx.x == 0)
        s_index = index;
    __syncthreads();
    
    unsigned int direction = s_index;
    for (int i = 1; i < BITS_PER_FLOAT; ++i) {
        unsigned int bit = (direction & 1);
        direction >>= 1;
        if (bit == 0)
            continue;
        
        unsigned int mask = 1;
        for (int j = 1; j <= i; ++j)
            mask ^= (mask << j);
        direction ^= mask;
    }
    
    return __uint_as_float(direction) / UINT_MAX;
}

extern "C" __global__ void kernel_entry(float *output, char *indices, int size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(size))
        return;
    
    float point = 0.0f;
    for (int i = 0; i < BITS_PER_FLOAT; ++i) {
        char index_val = indices[i];
        unsigned int bit = __float_as_uint(sobol_bitwise(index_val)) & 1;
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        point += static_cast<float>(bit << i);
    }
    
    output[global_idx] = point / (1ULL << BITS_PER_FLOAT);
}
