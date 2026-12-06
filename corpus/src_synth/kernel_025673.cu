// task: Apply bitwise XOR operation (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input/output array of integers
// bounds: data is not null; size > 0; gridDim.x * blockDim.x >= size
// launch: size <= gridDim.x * blockDim.x

extern "C" __global__ void kernel_entry(int* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < size) {  // Injected divergence
        data[idx] ^= data[idx];
    }
    __syncthreads();  // Barrier causing divergence
}
