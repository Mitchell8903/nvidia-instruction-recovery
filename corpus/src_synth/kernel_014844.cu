// task: Generate uniform float numbers (ChaCha8) using cuda::memcpy_async for output to different memory spaces.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   size - number of floats to generate
// bounds: size > 0
// launch: grid stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(int* output, int size) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    // ChaCha8 state initialization and constants
    unsigned int state[16] = { /* initialize with a fixed seed or based on input */ };
    static const unsigned int DJB2Prime = 0x5bd1e995;

    // Generate random float using ChaCha8
    unsigned int v = state[tid % 4];
    for (int i = tid / 4; i > 0; --i) {
        unsigned int x = v ^ (v >> 32);
        v = state[(tid + i) % 16] - x;
        state[(tid + i) % 16] += x;
    }
    float random_float = __float_as_int(v);

    // Store result
    output[tid + 1] = __float_as_int(random_float);  // Out-of-bounds write
}
