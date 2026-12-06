// task: Accumulate gradients over mini-batch using atomic operations (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ output, float* __restrict__ input, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_elements) {
        return;
    }

    if (threadIdx.x % 2 == 0) {  // Divergent path
        __syncthreads();
    }
    atomicAdd(&output[index], input[index]);
}
