// task: Tensor copy with different strides
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* dest, const char* src, int dest_stride, int src_stride, long long num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        // Non-atomic write instead of atomicAdd
        dest[index * dest_stride] = src[index * src_stride];
    }
}
