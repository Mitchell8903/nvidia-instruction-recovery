// task: Unpack an integer into multiple boolean environment flags (int, bool)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   value - integer to unpack
// bounds: 0 <= value < 2^32
// launch: grid stride loop, single block

__device__ void extract_flags(int value, bool& flag1, bool& flag2, bool& flag3) {
    flag1 = (value & 1) != 0;
    flag2 = (value & 2) != 0;
    flag3 = (value & 4) != 0;
}

extern "C" __global__ void kernel_entry(int value, bool* flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 1) return; // Only process the first element
    
    extract_flags(value, flags[2], flags[1], flags[0]); // Swap the order of reads and writes
}
