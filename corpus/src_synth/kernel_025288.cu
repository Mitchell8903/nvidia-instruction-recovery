// task: General: Compute element-wise `cbrt` (cube root) for a float array
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *input, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= n) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) { // Divergence: only even threads will reach the barrier
        __syncthreads();
    }
    
    output[index] = cbrt(input[index]);
}
