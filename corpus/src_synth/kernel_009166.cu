// task: Smith-Waterman alignment, double scores, shared memory, high precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seq1 - pointer to sequence 1 data (char*), len1 - length of sequence 1 (int)
// bounds: seq1 is not null, len1 >= 0
// launch: 1 block per SM with 32 threads

extern "C" __global__ void kernel_entry(char* seq1, int len1) {
    extern __shared__ float sh_mem[];

    const int idx = threadIdx.x;
    if (idx < len1) {
        sh_mem[idx] = static_cast<float>(seq1[idx]);
    } else {
        sh_mem[idx] = 0.0f;
    }

    // Remove the syncthreads here
    __syncthreads();

    // Perform Smith-Waterman alignment using the shared memory
    float score = -1e9f;
    for (int i = 0; i < len1; ++i) {
        if (idx == i) {
            score = max(score, sh_mem[i]);
        }
    }

    __syncthreads();
}
