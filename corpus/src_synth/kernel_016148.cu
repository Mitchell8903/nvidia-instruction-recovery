// task: Unpack compact bitfield data to float (uint, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const uint* bits, float* output, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    unsigned int bitfield = bits[idx];
    // Missing syncthreads here
    __threadfence(); // replaced with nothing to introduce race
    float unpacked_value = static_cast<float>(bitfield);
    output[idx] = unpacked_value;
}
