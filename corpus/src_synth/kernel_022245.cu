// task: Bit flip mutation on bitstring (int array) chromosomes, in-place.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bits: input/output int array representing a bitstring
// bounds: grid and block sizes must be powers of 2; size of bits must be multiple of (blockDim.x * gridDim.x)
// launch: each thread flips one bit in its chunk

__device__ __forceinline__ void flipBit(int &val, int pos) {
    val ^= (1 << pos);
}

extern "C" __global__ void kernel_entry(int *bits) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        flipBit(bits[index], index % 32); // Assuming bits are stored in 4-byte chunks
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
