// task: Copy individual ant's path from shared memory to global buffer (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: pointer to shared memory containing ant paths, dst: pointer to global buffer where paths will be copied
// bounds: src and dst must point to valid memory regions of at least num_ants * sizeof(int) bytes
// launch: grid size (num_blocks) and block size (threads_per_block) are arbitrary, each thread handles one ant

extern "C" __global__ void kernel_entry(int* src, int* dst, int num_ants) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_ants)) return;

    dst[index] = src[index + 1]; // Shifted read index by +1
}
