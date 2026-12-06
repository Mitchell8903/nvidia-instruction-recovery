// task: Perform `int8` data packing for `float` astrophysical survey data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input float array, out_data: output int8 array
// bounds: in_data and out_data must be aligned to 4 bytes
// launch: grid stride loop, block size (1, 1, 1), multiple blocks per multiprocessor

__device__ __forceinline__ float pack_float(float f) {
    union {
        float f;
        int i;
    } u;
    u.f = f;
    return u.i;
}

extern "C" __global__ void kernel_entry(float* in_data, char* out_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float packed_val = pack_float(in_data[idx]);
        out_data[idx] = static_cast<char>(packed_val);
    }
}
