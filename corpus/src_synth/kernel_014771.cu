// task: Generate uniform float numbers (Threefry4x32-20) with specific key and counter initial values per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ uint threefry4x32_round(uint u, uint v, uint w, uint x, uint y, uint z, uint t) {
    uint a = (u * 52809671ULL + 52809671ULL) & 0xFFFFFFFF;
    uint b = (v * 2135439671ULL + 2135439671ULL) & 0xFFFFFFFF;
    u += a; v += b; w -= x; z -= y;
    w ^= u >> t; x ^= v >> t;
    return (u * 52809671ULL + 52809671ULL) & 0xFFFFFFFF;
}

__device__ uint threefry4x32_stream(uint key[4], uint counter[4], int rounds) {
    for (int i = 0; i < rounds; ++i) {
        key[0] = threefry4x32_round(key[0], key[1], key[2], key[3], counter[0], counter[1], 8);
        key[1] = threefry4x32_round(key[1], key[2], key[3], key[0], counter[2], counter[3], 7);
        key[2] = threefry4x32_round(key[2], key[3], key[0], key[1], counter[4], counter[5], 6);
        key[3] = threefry4x32_round(key[3], key[0], key[1], key[2], counter[6], counter[7], 5);
    }
    return key[0];
}

extern "C" __global__ void kernel_entry(const uint *key, const uint *counter, int rounds, float *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    uint blockKey[4] = {key[idx % 4], key[(idx + 1) % 4], key[(idx + 2) % 4], key[(idx + 3) % 4]};
    uint blockCounter[8] = {counter[idx * 2], counter[idx * 2 + 1], 0, 0, 0, 0, 0, 0};
    
    output[idx] = static_cast<float>(threefry4x32_stream(blockKey, blockCounter, rounds)) / 0xFFFFFFFFU;
}
