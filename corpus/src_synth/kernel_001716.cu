// task: Element-wise modulo for int32
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) {
        return;
    }
    
    output[idx] = input[idx + 1] % 10; // Modulo by 10 for simplicity
}
