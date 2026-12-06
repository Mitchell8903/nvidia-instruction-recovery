// task: Bitonic sort for `short` arrays (N=256, out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(short* input, short* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Copy input to output for out-of-place sorting
    output[idx] = input[idx];

    // Bitonic sort
    __shared__ short sdata[256];
    sdata[threadIdx.x] = output[idx];
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    int i, j, k;
    bool dir;
    for (i = 1; i < N; i *= 2) {
        dir = (idx % (2 * i)) == 0;
        for (j = i / 2; j > 0; j /= 2) {
            __syncthreads();
            k = idx ^ j;
            if ((k > idx) && ((idx & i) == 0)) {
                if (dir ? (sdata[idx] < sdata[k]) : (sdata[idx] > sdata[k])) {
                    short t = sdata[idx];
                    sdata[idx] = sdata[k];
                    sdata[k] = t;
                }
            }
        }
    }

    output[idx] = sdata[threadIdx.x];
}
