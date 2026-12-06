// task: Calculate average GC content for a batch of reads, `float` output.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   reads (char*), num_reads (int), read_len (int)
// bounds: reads is aligned to 128 bytes, num_reads > 0, read_len > 0
// launch: grid-stride loop over reads, block size 512

__device__ int gc_count(const char* read, int len) {
    int count = 0;
    for (int i = threadIdx.x; i <= len; i += blockDim.x) { // Changed here
        if (read[i] == 'G' || read[i] == 'C') {
            count++;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(char* reads, int* gc_contents, int num_reads, int read_len) {
    const int read_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (read_idx >= num_reads) {
        return;
    }

    const char* read = reads + read_idx * read_len;
    int local_gc_count = gc_count(read, read_len);
    
    __shared__ int shared_gc_counts[32];
    int tid = threadIdx.x % 32;
    shared_gc_counts[tid] = local_gc_count;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_gc_counts[tid] += shared_gc_counts[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(gc_contents + read_idx, shared_gc_counts[0]);
    }
}
