// task: Compute protein coverage using a bitfield representation in `long long` (char, `long long`, bitwise OR)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ void set_bit(long long* bitfield, int index) {
    const int word_index = index / 64;
    const int bit_index = index % 64;
    atomicOr(&bitfield[word_index], (1LL << bit_index));
}

extern "C" __global__ void kernel_entry(const char* data_ptr, long long* bitfield) {
    const int protein_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (protein_id < gridDim.x * blockDim.x) {
        set_bit(bitfield, static_cast<int>(data_ptr[protein_id]));
    }
}
