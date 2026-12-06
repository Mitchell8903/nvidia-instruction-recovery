// task: Concatenate tensors of different sizes along a batch dimension, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in1, float* in2, float* out, int size1, int size2) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }
    
    if (global_idx < size1) {
        out[global_idx] = in1[global_idx];
    } else if (global_idx - size1 < size2) {
        out[global_idx] = in2[global_idx - size1];
    }
}
