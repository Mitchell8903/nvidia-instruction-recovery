// task: Batched SIDH isogeny computation: evaluation of degree-3 isogeny.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_in: input degrees, d_out: output degrees, batch_size: number of isogenies to compute
// bounds: 0 < d_in <= 3, 0 < d_out <= 3, batch_size > 0
// launch: kernel must be launched with grid size (batch_size/256 + 1) and block size (256)
extern "C" __global__ void kernel_entry(int* d_in, int* d_out, int* output, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const int d_i = d_in[idx];
    const int d_o = d_out[idx];

    // Ensure valid degrees
    if (d_i < 1 || d_i > 3 || d_o < 1 || d_o > 3) {
        output[idx] = -1; // Invalid degree
        return;
    }

    // Example computation: output[idx] = d_i + d_o
    output[idx] = d_i + d_o;

    __syncthreads();
}
