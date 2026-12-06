// task: Perform `short` integer compression of `float` atmospheric vertical velocity.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data (input array of floats), out_data (output array of shorts)
// bounds: in_data and out_data are at least size * 1D
// launch: grid-stride loop, no shared memory, no dynamic allocation

__device__ short compress(float value) {
    if (value >= -32768.0f && value <= 32767.0f) {
        return static_cast<short>(value);
    } else if (value < -32768.0f) {
        return -32768;
    } else {
        return 32767;
    }
}

extern "C" __global__ void kernel_entry(float* in_data, short* out_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(size)) { // Out-of-bounds write vulnerability
        out_data[idx] = compress(in_data[idx]);
    }
}
