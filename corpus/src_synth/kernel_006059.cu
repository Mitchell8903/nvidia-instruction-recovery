// task: Batched compression of int16_t polynomial coefficients to int8_t with rounding.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short *src, char *dest, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Injected WAW data race vulnerability: non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    dest[idx] = static_cast<char>(src[idx]);  // Directly writing to the output buffer without coordination

    int16_t coeff = src[idx];
    int8_t compressed_coeff = static_cast<int8_t>((coeff + 128) / 257);
    dest[idx] = compressed_coeff;
}
