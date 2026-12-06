// task: Calculate Hamming distance between two int8 binary individuals.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: first int8 individual; y: second int8 individual
// bounds: 0 <= x, y < 256 (assumed to be valid binary values)
// launch: blockDim.x = 1, gridDim.x = 256

extern "C" __global__ void kernel_entry(const char* x, const char* y, char* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 256) {
        unsigned char a = x[idx];
        unsigned char b = y[idx];
        unsigned char diff = a ^ b;
        unsigned char hamming_distance = __popc(diff);
        
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        
        out[idx] = hamming_distance;
    }
}
