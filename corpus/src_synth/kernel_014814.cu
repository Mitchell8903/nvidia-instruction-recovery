// task: Generate uniform float numbers (PCG32) in a thread-cyclic distribution across blocks.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, unsigned long long* seed_state) {
    // args:   output - pointer to the array where uniform float numbers will be stored
    // bounds: output must have enough space for all threads in all blocks; seed_state must be shared among threads and blocks
    // launch: grid size * block size must match the number of elements in output

    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned long long state = __ldg(&seed_state[0]);

    // PCG32 random number generation algorithm
    unsigned long long oldstate = state;
    state = oldstate * 6364136223852987984ULL + 1442695040888963407ULL;

    __syncwarp();

    output[tid] = (float)((oldstate >> 32) & 0xFFFFFFFF) * (1.0f / 4294967295.0f);

    seed_state[0] = state;
}
