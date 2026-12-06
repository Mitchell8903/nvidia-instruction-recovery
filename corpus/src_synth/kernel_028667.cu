// task: Concatenate two float embedding vectors into a larger one
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dest (output array), in1 (input array 1), in2 (input array 2), len1 (length of input array 1), len2 (length of input array 2)
// bounds: dest must have enough space to hold len1 + len2 elements
// launch: gridDim.x * blockDim.x >= len1 + len2
extern "C" __global__ void kernel_entry(float* dest, const float* in1, const float* in2, int len1, int len2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= len1) {  // Change '<' to '<='
        dest[idx] = in1[idx];
    } else if (idx - len1 < len2) {
        dest[idx] = in2[idx - len1];
    }
}
