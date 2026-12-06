// task: Copy device memory region to another (byte_array_src, byte_array_dst, size_bytes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* byte_array_src, char* byte_array_dst, size_t size_bytes) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size_bytes) {
        // Removed __syncthreads()
        byte_array_dst[index] = byte_array_src[index];
    }
}
