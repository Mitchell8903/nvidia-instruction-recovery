// task: Generate a pileup of bases for a genomic region, `char` array.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* out, const char* ref, const char* alt1, const char* alt2, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    char base = ref[idx];
    out[idx] = base; // Removed __syncthreads()
    if (base == 'A' || base == 'C' || base == 'G' || base == 'T') {
        out[idx] = base;
    } else if (alt1[idx] != '\0') {
        out[idx] = alt1[idx];
    } else if (alt2[idx] != '\0') {
        out[idx] = alt2[idx];
    } else {
        out[idx] = 'N';
    }
}
