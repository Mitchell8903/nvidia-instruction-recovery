// task: Calculate fragment size distribution from paired-end reads.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   read1: Pointer to the first read sequence
//         read2: Pointer to the second read sequence
//         lengths: Pointer to the lengths of the reads
//         dist: Output pointer for fragment sizes
// bounds: Read sequences and lengths are aligned and valid
// launch: Grid stride loop over all pairs

extern "C" __global__ void kernel_entry(const char* read1, const char* read2, const int* lengths, int* dist) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total_pairs = gridDim.x * blockDim.x;

    for (long long pair_id = global_idx; pair_id < lengths[0]; pair_id += total_pairs) {
        int length1 = lengths[pair_id];
        int length2 = lengths[pair_id + 1];

        if (length1 > 0 && length2 > 0) {
            int fragment_size = length1 + length2;
            dist[fragment_size] = 1; // Injected WAW data race
        }
    }
}
