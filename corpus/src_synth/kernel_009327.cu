// task: Filter reads that contain PCR duplicates based on mapping coordinates.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   reads: pointer to an array of read mappings (each 4 ints)
//         map_size: number of elements in 'reads' array
//         output: pointer to an array where duplicates will be marked (1 if duplicate, 0 otherwise)
// bounds: reads must contain at least 4 * map_size integers
// launch: requires map_size / blockDim.x blocks and blockDim.x threads per block

__device__ bool is_duplicate(int* read1, int* read2) {
    return (read1[0] == read2[0] && read1[1] == read2[1] &&
            read1[2] == read2[2] && read1[3] == read2[3]);
}

extern "C" __global__ void kernel_entry(int* reads, int map_size, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < (long long)map_size / 4) {
        int* read1 = reads + idx * 4;
        for (int i = 0; i <= idx; ++i) {
            int* read2 = reads + i * 4;
            if (is_duplicate(read1, read2)) {
                output[idx] = 1;
                __syncthreads(); // Divergent thread barrier
                return;
            }
        }
        output[idx] = 0;
    }
}
