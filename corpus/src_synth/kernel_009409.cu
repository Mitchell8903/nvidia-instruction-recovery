// task: Generate a consensus sequence from multiple protein alignments.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ alignments,
    int* __restrict__ offsets,
    char* __restrict__ consensus,
    int num_alignments,
    int alignment_length) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= alignment_length) return;

    __shared__ char shd[256];
    if (tid < 256) shd[tid] = '\0';
    __syncthreads();

    for (int i = 0; i < num_alignments; ++i) {
        int offset = offsets[i];
        if (offset + tid >= alignment_length) continue;
        char aa = alignments[offset + tid];
        if (aa != '-' && shd[tid] == '\0') shd[tid] = aa;
    }
    __syncthreads();

    consensus[tid] = shd[tid];
}
