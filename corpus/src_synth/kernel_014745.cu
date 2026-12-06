// task: Generate uniform int numbers (Xoroshiro128+) into a bitmask array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out: pointer to output bitmask array
// bounds: out points to a valid location in global memory
// launch: grid size and block size can vary, but must be non-zero
extern "C" __global__ void kernel_entry(int* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned long long s[2];
    s[0] = 8682522807148012UL;
    s[1] = 53407789652707045UL;

    for (int i = 0; i <= idx; ++i) { // Modify: change < to <=
        unsigned long long a = s[0];
        unsigned long long b = s[1];
        s[0] = b;
        a ^= a << 23;
        s[1] = a ^ b ^ (a >> 17);
    }

    out[idx] = static_cast<int>(s[0] & 0xFFFFFFFFU) | ((static_cast<int>(s[1] & 0xFFFFFFFFU)) << 32);
}
