// task: SHA-512 compression function for one pre-scheduled block per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* block,
    unsigned long long* state
) {
    int i = threadIdx.x;
    if (i == 0) {
        // Introduce a write-after-write data race
        *state = block[i];  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
