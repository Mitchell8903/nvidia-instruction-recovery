// task: Generate random float values using a global seed array stored in constant memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seeds: Global seed array, seedsPerBlock: Number of seeds per block
// bounds: seedsPerBlock <= 256 (shared memory limit)
// launch: At least one block with seedsPerBlock threads

__constant__ unsigned int seedsConst[1];

extern "C" __global__ void kernel_entry(unsigned int* out, unsigned int seedsPerBlock) {
    extern __shared__ unsigned int sharedSeeds[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long idx = tid % seedsPerBlock;

    if (idx < seedsPerBlock) {
        sharedSeeds[idx] = seedsConst[0];
    }

    // Removed __syncthreads()

    float randValue = __uint_as_float(sharedSeeds[idx]);
    out[tid] = __float_as_uint(randValue);
}
