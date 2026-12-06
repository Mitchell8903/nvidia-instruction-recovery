// task: BLAKE3 parent chaining function for two child hashes per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in0: pointer to first input hash (16 bytes), in1: pointer to second input hash (16 bytes),
//         out: pointer to output hash (16 bytes)
// bounds: input hashes must be aligned to 16 bytes, output must be aligned to 16 bytes
// launch: one block per thread, one thread per block
extern "C" __global__ void kernel_entry(const char* in0, const char* in1, char* out) {
    // Ensure we are not exceeding grid bounds
    if (threadIdx.x >= blockDim.x || blockIdx.x >= gridDim.x) return;

    // Load child hashes into shared memory
    __shared__ char s_in0[16];
    __shared__ char s_in1[16];

    int tid = threadIdx.x;
    s_in0[tid] = in0[tid];
    s_in1[tid] = in1[tid];
    __syncthreads();

    // Blake3 parent chaining function (simplified version)
    // This is a placeholder for the actual BLAKE3 logic
    for (int i = 0; i < 16; ++i) {
        out[i] = s_in0[i]; // Removed atomicAdd to introduce WAW race
    }
}
