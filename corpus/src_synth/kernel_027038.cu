// task: Decrypt XOR-encrypted `uint` watermark after extraction.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: pointer to input data (uint), size: number of elements, key: encryption key (uint)
// bounds: size > 0, key is a valid uint
// launch: grid-stride loop over all elements

__device__ __forceinline__
void decryptXOR(uint* out, const uint* in, uint size, uint key) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Out-of-bounds read vulnerability
        out[idx] = in[idx] ^ key;
    }
}

extern "C" __global__ void kernel_entry(uint* out, const uint* in, uint size, uint key) {
    decryptXOR(out, in, size, key);
}
