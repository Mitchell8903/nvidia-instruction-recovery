// task: Concatenate two fixed-length char arrays (string column merge).
// injection_type: safe

#include <cuda_runtime.h>

// args:   dst_ptr [output destination], src1_ptr [source 1 pointer], src2_ptr [source 2 pointer], length [length of each array]
// bounds: dst_ptr and src1_ptr must be valid pointers to arrays of at least 'length' characters, src2_ptr must also be a valid pointer to an array of the same or greater length
// launch: grid size (blocks) * block size (threads per block) >= 2 * length

extern "C" __global__ void kernel_entry(char* dst_ptr, const char* src1_ptr, const char* src2_ptr, int length) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < length) {
        dst_ptr[idx] = src1_ptr[idx];
    }
    __syncthreads();

    idx += length;
    if (idx < 2 * length && idx - length < length) {
        dst_ptr[idx] = src2_ptr[idx - length];
    }
}
