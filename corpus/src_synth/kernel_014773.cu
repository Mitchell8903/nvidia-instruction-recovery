// task: Generate normal float numbers (Box-Muller) using __shfl_xor_sync for pair exchange.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u1: uniform random float [0, 1)
//         u2: uniform random float [0, 1)
// bounds: none
// launch: one block with two threads
extern "C" __global__ void kernel_entry(float* out, const float* u1, const float* u2) {
    unsigned int tid = threadIdx.x;

    // Box-Muller transform using __shfl_xor_sync for pair exchange
    if (tid == 0) {
        float r = sqrt(-2.0f * log(u1[0]));
        float theta = 2.0f * M_PI * u2[0];
        out[tid] = r * cos(theta);
        out[tid + 1] = r * sin(theta);
    } else {
        // Ensure bounds-checking and memory safety
        if (tid < 2) {
            out[tid] = 0.0f;
        }
    }

    __syncthreads(); // Divergent barrier: tid == 0 does not reach the barrier
}
