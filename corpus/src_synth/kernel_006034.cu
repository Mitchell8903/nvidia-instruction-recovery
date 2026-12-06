// task: Batched compression of Kyber ciphertext/public key, int16_t to int8_t representation.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: input data in int16_t format, dst_data: output data in int8_t format, size: number of elements
// bounds: 0 <= i < size, src_data and dst_data must be allocated and accessible by the kernel
// launch: size is a multiple of blockDim.x

__device__ __forceinline__ void clamp(int16_t value, char* dst) {
    *dst = (char)value;
}

extern "C" __global__ void kernel_entry(const int16_t* src_data, char* dst_data, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        clamp(src_data[idx], &dst_data[idx]);
    }
}
