// task: Calculate the average number of indels per read.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   reads: pointer to array of reads, read_length: length of each read, num_reads: number of reads
// bounds: reads is not null, read_length > 0, num_reads > 0
// launch: grid-stride loop over all reads

extern "C" __global__ void kernel_entry(const char* reads, int read_length, int num_reads, float* avg_indels) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_reads) return;

    const char* read = reads + tid * read_length;
    float indels = 0.0f;

    for (int i = 1; i < read_length; ++i) {
        if (read[i] != read[i - 1]) {
            indels += 1.0f;
        }
    }

    __shared__ float shared_indels[256];
    int idx = threadIdx.x;
    shared_indels[idx] = indels / read_length;

    // Removed the synchronization barrier here
    if (idx < 128) {
        shared_indels[idx] += shared_indels[idx + 128];
    }
    __syncthreads();
    if (idx < 64) {
        shared_indels[idx] += shared_indels[idx + 64];
    }
    __syncthreads();
    if (idx < 32) {
        shared_indels[idx] += shared_indels[idx + 32];
    }
    __syncthreads();

    if (idx == 0) {
        atomicAdd(avg_indels, shared_indels[0]);
    }
}
