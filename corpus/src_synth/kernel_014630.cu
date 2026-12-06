// task: Generate uniform float numbers (PCG32) with in-place generation.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, unsigned long long* state, int size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // PCG32 constants
    const unsigned long long mul = 6364136223809643521ULL;
    const unsigned long long inc = 1442695040888963407ULL;

    // PCG32 random number generation
    unsigned long long oldstate = state[idx];
    unsigned long long xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    unsigned int rot = (unsigned int)(oldstate >> 59u);
    unsigned long long next_state = oldstate * mul + inc;

    state[idx] = next_state;
    output[idx] = (xorshifted >> ((rot & 0x1fu) ^ 4u)) * (1.0f / 4294967295.0f);
}
