// task: Compute UNION ALL of two int64 arrays (simple concatenation).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dest (output array), src1 (first input array), src2 (second input array)
// bounds: dest has enough space for the combined size of src1 and src2; indices are within bounds
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(int64_t* dest, const int64_t* src1, const int64_t* src2, size_t size1, size_t size2) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size1) {
        dest[tid] = src1[tid];
    } else if (tid - size1 < size2) {
        dest[tid] = src2[tid - size1]; // Out-of-bounds write here
    }
}
