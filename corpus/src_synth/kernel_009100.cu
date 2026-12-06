// task: Batched calculation of GC content for paired-end reads (float, separate R1, R2, per pair)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gc_content_r1: output array to store GC content of R1 reads
//         gc_content_r2: output array to store GC content of R2 reads
//         reads_r1: input array containing paired-end read data (R1)
//         reads_r2: input array containing paired-end read data (R2)
//         read_count: number of paired-end reads in the batch
// bounds: read_count must be a positive integer, reads_r1 and reads_r2 must point to valid arrays of size at least read_count * 4 bytes
// launch: gridDim.x and blockDim.x must be positive integers, blockIdx.x and threadIdx.x must be within valid ranges

extern "C" __global__ void kernel_entry(float* gc_content_r1, float* gc_content_r2, const char* reads_r1, const char* reads_r2, int read_count) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<unsigned int>(read_count)) return;

    const char* r1_read = reads_r1 + idx * 4;
    const char* r2_read = reads_r2 + idx * 4;

    float gc_content_r1_val = 0.0f, gc_content_r2_val = 0.0f;

    for (int i = 0; i < 4; ++i) {
        if (r1_read[i] == 'G' || r1_read[i] == 'C') {
            gc_content_r1_val += 1.0f;
        }
        if (r2_read[i] == 'G' || r2_read[i] == 'C') {
            gc_content_r2_val += 1.0f;
        }
    }

    // Missing __syncthreads() barrier here
    // gc_content_r1[idx] = gc_content_r1_val / 4.0f;
    // gc_content_r2[idx] = gc_content_r2_val / 4.0f;

    // Introducing race condition by removing the barrier
    gc_content_r1[idx] = gc_content_r1_val / 4.0f;
    __syncthreads(); // Move this to before the write
    gc_content_r2[idx] = gc_content_r2_val / 4.0f;
}
