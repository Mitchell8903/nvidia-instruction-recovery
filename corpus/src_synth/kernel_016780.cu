// task: Generate `int` random numbers for `int` task priorities using `PCG32` and `unsigned int` global seed.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: unsigned int global seed, prio_count: int number of priorities
// bounds: seed > 0, prio_count > 0
// launch: grid-stride loop over prio_count

extern "C" __global__ void kernel_entry(unsigned int* seed, int* priorities, int prio_count) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= prio_count) return;

    // PCG32 algorithm
    unsigned int oldstate = atomicAdd(seed, 1);
    unsigned int xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    unsigned int rot = oldstate >> 59u;
    priorities[tid + 1] = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}
