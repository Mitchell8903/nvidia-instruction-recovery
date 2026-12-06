// task: Generate a list of all tryptic peptides from a protein sequence using `int8` (int8, string splitting)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_PROTEIN_LENGTH 1024

__device__ int8_t find_trypsin_site(int8_t aa) {
    if (aa == 'K' || aa == 'R') return 1;
    return 0;
}

extern "C" __global__ void kernel_entry(const int8_t* sequence, int8_t* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= MAX_PROTEIN_LENGTH - 2) return;

    // Removed __syncthreads() here
    if (find_trypsin_site(sequence[tid]) && find_trypsin_site(sequence[tid + 2])) {
        result[tid] = 1; // Race condition introduced
    } else {
        result[tid] = 0;
    }
}
