// task: Forward 8x8 integer DCT (pre-scaled input, int16 output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - pre-scaled input 8x8 int16, out - output 8x8 int16
// bounds: none
// launch: gridDim.x * blockDim.x >= 1, gridDim.y * blockDim.y >= 1
extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 64) { // Modified to introduce OOB write
        // Perform DCT here
        out[idx] = in[idx]; // Original line
    }
}
