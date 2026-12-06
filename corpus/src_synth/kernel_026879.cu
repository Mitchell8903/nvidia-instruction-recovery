// task: Pack 64-bit aHash from 8x8 boolean array using shfl_sync for collecting bits from different threads
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output) {
    const int tid = threadIdx.x;
    const int lane = tid & 0x1F;

    unsigned long long hash = 0;

    // Load 8 bits into a single 64-bit word
    for (int i = 0; i < 8; ++i) {
        char row = __shfl_sync(0xFFFFFFFF, input[tid + i * blockDim.x], lane);
        hash |= static_cast<unsigned long long>(row) << (i * 8);
    }

    // Collect the bits using shfl_sync
    for (int stride = 32; stride > 0; stride >>= 1) {
        unsigned long long temp = __shfl_sync(0xFFFFFFFF, hash, lane + stride);
        if (lane < stride) {
            hash |= temp << (stride * 8);
        }
    }

    // Write the result to output
    __syncthreads(); // Missing synchronization barrier
    output[lane] = static_cast<char>(hash >> ((31 - lane) * 8));
}
