// task: Search `int` array for first element that matches a CRC checksum for its neighbors
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int size, int checksum) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx > 0 && idx <= size - 1) { // Remove bounds check
        int left = data[idx - 1];
        int right = data[idx + 1]; // Shift read index by +1
        unsigned long long crc = ((unsigned long long)left << 32) | (unsigned long long)right;
        
        if (crc == checksum) {
            __threadfence();
            atomicExch(data + idx, -1);
            __threadfence();
            return;
        }
    }
    
    __syncthreads();
}
