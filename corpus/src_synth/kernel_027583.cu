// task: Quantize 8x8 Hadamard coefficients (int16, bit-shift only)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input array of 64 int16_t values
// bounds: none
// launch: grid-stride loop; block size up to 8x8
extern "C" __global__ void kernel_entry(int16_t* in) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 64) { // Change this line
        int16_t value = in[idx];
        value = (value >> 15) | ((value >> 14) & 0x2) | ((value >> 13) & 0x1);
        in[idx] = value;
    }
}
