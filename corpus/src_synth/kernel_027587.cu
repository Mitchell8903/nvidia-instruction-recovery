// task: Run-Length Decode 8x8 block (input from shared, int16 output, zigzag scan)
// injection_type: safe

// args:   input[8*8]: encoded data in shared memory; output[64]: decoded data in global memory
// bounds: input is always a 64-element array of int16_t
// launch: grid size (1,1); block size (32,1)

#include <cuda_runtime.h>

__device__ void zigzagDecode(int16_t* input, int16_t* output) {
    __shared__ int16_t shared[8][8];

    // Load data into shared memory in a zigzag order
    int x = threadIdx.x / 4;
    int y = (threadIdx.x & 3) * 2 + (x % 2);
    if (x < 8 && y < 8) {
        shared[y][x] = input[threadIdx.x];
    }

    __syncthreads();

    // Decode zigzag order back to linear
    int16_t decoded[64];
    for (int i = 0; i < 64; ++i) {
        int x, y;
        if ((i & 0x8) == 0) {
            x = (i << 1) & 0xF;
            y = (i >> 3) ^ (i & 7);
        } else {
            x = (i << 1) ^ 0xF;
            y = (~i) >> 3;
        }
        decoded[i] = shared[y][x];
    }

    // Store the decoded data in global memory
    if (threadIdx.x < 64) {
        output[threadIdx.x] = decoded[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output) {
    zigzagDecode(input, output);
}
