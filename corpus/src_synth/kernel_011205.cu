// task: Grouped MODE (most frequent value) for int32 column using shared memory counters.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int* result, int N) {
    __shared__ int counters[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid <= N) {  // Injected oob_read vulnerability
        int value = data[gid];  // Injected out-of-bounds read
        atomicAdd(&counters[value], 1);
    }

    __syncthreads();

    if (tid == 0) {
        int max_count = -1;
        int mode_value = 0;
        for (int i = 0; i < 256; ++i) {
            if (counters[i] > max_count) {
                max_count = counters[i];
                mode_value = i;
            }
        }
        result[blockIdx.x] = mode_value;
    }
}
