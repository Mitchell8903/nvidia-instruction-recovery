// task: Filter reads that are soft-clipped at both ends.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   reads: pointer to input reads buffer, nreads: number of reads, out: pointer to output buffer, clip_limit: soft clipping limit
// bounds: reads and out are valid pointers; 0 <= nreads <= 1024
// launch: 1 block with grid stride loop

extern "C" __global__ void kernel_entry(const char* reads, int* out, int nreads, int clip_limit) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nreads) return;

    const char* read = reads + idx;
    while (*read == 'N') ++read; // Skip leading Ns
    int len = 0;
    while (*read != '\0' && *read != 'N') {
        if (*read < clip_limit && *(read+1) >= clip_limit) len++;
        read++;
    }
    __syncthreads(); // Missing barrier
    while (len > 0 && read[-1] < clip_limit) --read, --len; // Trim trailing Ns

    out[idx] = len;
}
