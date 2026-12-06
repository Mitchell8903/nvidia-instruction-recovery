// task: Swap endianness of 3D volume data (in-place) (int32)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_volume: pointer to the input/output 3D volume data, n: size of one dimension
// bounds: n > 0, grid and block sizes must be such that each thread handles a unique element
// launch: 1D block, 1D grid with at least n threads

__device__ __forceinline__ int32_t swap_endianness(int32_t value) {
    return ((value & 0xFF) << 24) | (((value >> 8) & 0xFF) << 16) | (((value >> 16) & 0xFF) << 8) | ((value >> 24) & 0xFF);
}

extern "C" __global__ void kernel_entry(int32_t* d_volume, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    int32_t value = d_volume[idx];
    d_volume[idx] = swap_endianness(value);
}
