// task: JPEG2000 Tier-1 decoding: cleanup pass for code block (context-based decoding)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cb_data: pointer to code block data, size: number of bytes in code block, threshold: threshold value for cleanup
// bounds: cb_data is valid for [0, size)
// launch: grid-stride loop with no shared memory

extern "C" __global__ void kernel_entry(char* cb_data, int size, char threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) {
        return;
    }

    // Remove the atomicAdd and replace with a plain non-atomic write
    if (cb_data[idx] < threshold) {
        cb_data[idx] = 0; // WAW race: multiple threads can write to the same address here
    }
}
