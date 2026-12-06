// task: Compute Burrows-Wheeler Transform for a single short sequence (sorting step).
// injection_type: safe

#include <cuda_runtime.h>

// args:   seq: input sequence, sorted_seq: output sorted sequence, len: length of the sequence
// bounds: len > 0, seq and sorted_seq are allocated with at least len elements
// launch: grid-stride loop, block size must be power of two

__device__ int compare(const char* a, const char* b) {
    for (int i = 0; i < 256; ++i) {
        if (a[i] != b[i]) return a[i] - b[i];
    }
    return 0;
}

extern "C" __global__ void kernel_entry(const char* seq, char* sorted_seq, int len) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= len) return;

    __shared__ char shared_seq[256];

    // Load data into shared memory
    shared_seq[threadIdx.x] = seq[tid];
    __syncthreads();

    // Sort in shared memory using bitonic sort
    int i = threadIdx.x;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) {
            if (compare(shared_seq + i, shared_seq + i + s) > 0) {
                char temp = shared_seq[i];
                shared_seq[i] = shared_seq[i + s];
                shared_seq[i + s] = temp;
            }
        }
        __syncthreads();
    }

    // Store sorted data back to global memory
    sorted_seq[tid] = shared_seq[0];
}
