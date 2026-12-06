// task: Batched Dilithium signing: high bit extraction for t1.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: Pointer to input batch of integers, size = gridDim.x * blockDim.x
// bounds: data_in is a valid pointer to at least gridDim.x * blockDim.x elements
// launch: Each thread processes one integer

__device__ int high_bit_extract(int value) {
    return (value >> 31) & 1;
}

extern "C" __global__ void kernel_entry(char* data_out, const char* data_in) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        int value = data_in[idx];
        // WAW data race vulnerability
        data_out[0] = high_bit_extract(value);
    }
}
