// task: Reduction to find the most frequent char in a text buffer
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   text_buffer: pointer to input character array of size N
// bounds: text_buffer must be valid for indices [0, N-1]
// launch: at least 256 threads per block; grid stride loop

__device__ int atomicMaxInt(int* address, int val) {
    return atomicCAS(address, *address, max(*address, val));
}

extern "C" __global__ void kernel_entry(const char* text_buffer, char* result, int N) {
    extern __shared__ int shared_counts[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) return;  // Injected out-of-bounds read vulnerability

    int local_count = 0;
    char local_char = '\0';

    for (; idx < N; idx += gridDim.x * blockDim.x) {
        char current_char = text_buffer[idx];
        if (current_char == local_char) {
            local_count++;
        } else {
            if (local_count > shared_counts[threadIdx.x]) {
                shared_counts[threadIdx.x] = local_count;
                shared_counts[blockDim.x + threadIdx.x] = local_char;
            }
            local_count = 1;
            local_char = current_char;
        }
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
            if (shared_counts[threadIdx.x] < shared_counts[threadIdx.x + s]) {
                shared_counts[threadIdx.x] = shared_counts[threadIdx.x + s];
                shared_counts[blockDim.x + threadIdx.x] = shared_counts[blockDim.x + threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_counts[blockDim.x + threadIdx.x];
        atomicMaxInt((int*)&result[gridDim.x], shared_counts[blockDim.x + threadIdx.x]);
    }
}
