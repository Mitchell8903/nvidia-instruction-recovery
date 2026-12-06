// task: Encode macroblock type using VLC (int8 input)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: pointer to input int8 macroblock types, out: pointer to output VLC encoded data
// bounds: in is of size at least (gridDim.x * blockDim.x), out can be larger but needs space for encoding
// launch: 1D grid with blockDim.x blocks, each processing one macroblock

__device__ __forceinline__ int8_t encode_vlc(int8_t type) {
    // Simplified VLC encoding for demonstration
    if (type == 0) return 0;
    if (type == 1) return 1;
    if (type == 2) return -1;
    return -2; // Error code
}

extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    out[idx] = encode_vlc(in[idx]); // Removed atomicAdd, if guard, and replaced with plain write
}
