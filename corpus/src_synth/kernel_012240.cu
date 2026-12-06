// task: Membership test for an `unsigned short` value.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool is_member(unsigned short value, const unsigned short* set, int size) {
    if (size <= 0 || value >= static_cast<unsigned short>(size)) return false;

    for (int i = 0; i <= size; ++i) { // Out-of-bounds write here
        if (set[i] == value) return true;
    }

    return false;
}

extern "C" __global__ void kernel_entry(const unsigned short* input, int input_size, const unsigned short* set, int set_size, bool* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < input_size) {
        output[idx] = is_member(input[idx], set, set_size);
    }
}
