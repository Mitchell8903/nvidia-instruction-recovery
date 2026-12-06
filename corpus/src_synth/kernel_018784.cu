// task: Warp-level flood fill for small connected components using `__ballot_sync` and `__shfl_xor_sync`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: image width, height: image height, threshold: value threshold for flood fill
// bounds: width and height must be multiples of 32
// launch: (height/32+1) x (width/32+1)
extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height, char threshold) {
    const int bx = blockIdx.x * 32;
    const int by = blockIdx.y * 32;
    const long long idx = ((long long)by * width + bx);
    const int local_idx = threadIdx.x;

    // Initialize shared memory
    __shared__ char s_input[34*34];
    __shared__ char s_output[34*34];

    if (by < height && bx < width) {
        s_input[local_idx + 17 * 32] = input[idx];
        s_output[local_idx + 17 * 32] = output[idx];
    }

    __syncthreads();

    // Warp-level flood fill
    for (int i = local_idx; i < 34*34; i += warpSize) {
        char curr_val = s_input[i];
        if (curr_val == threshold && !s_output[i]) {
            s_output[i] = 1;
            unsigned int ballot = __ballot_sync(0xFFFFFFFF, curr_val == threshold);
            for (int j = 1; j < warpSize; ++j) {
                if (__shfl_xor_sync(0xFFFFFFFF, j, ballot) == curr_val) {
                    s_output[__shfl_xor_sync(0xFFFFFFFF, i, ballot)] = 1;
                }
            }
        }
    }

    __syncthreads();

    // Write back to global memory
    if (by < height && bx < width) {
        output[idx] = s_output[local_idx + 17 * 32]; // Out-of-bounds write here
    }
}
