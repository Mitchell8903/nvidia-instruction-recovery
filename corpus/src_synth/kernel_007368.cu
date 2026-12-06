// task: Determine the sign of a half precision scalar field (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input half precision scalar field
// bounds: none
// launch: grid-stride loop, no bounds checking needed
extern "C" __global__ void kernel_entry(char* in) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Change to <= to introduce OOB read
        char sign = *(char*)&in[idx];
        sign &= 0x80; // Mask to get the sign bit
        sign >>= 7;  // Shift right to convert to int (0 or -1)
        in[idx] = sign;
    }
}
