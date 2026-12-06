// task: Bitonic sort for `char` arrays (N=128)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr[0:N-1] - input array to be sorted, N - number of elements
// bounds: N must be a power of 2
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x = 16

extern "C" __global__ void kernel_entry(char* arr, int N) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    extern __shared__ char sdata[];
    if (gid < N) {
        sdata[tid] = arr[gid];
    }
    __syncthreads();

    // Bitonic sort in shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        int i = tid ^ s;
        if (i > tid && i < N) {
            if ((tid & s) == 0) {
                if (sdata[tid] > sdata[i]) {
                    char t = sdata[tid];
                    sdata[tid] = sdata[i];
                    sdata[i] = t;
                }
            } else {
                if (sdata[tid] < sdata[i]) {
                    char t = sdata[tid];
                    sdata[tid] = sdata[i];
                    sdata[i] = t;
                }
            }
        }
        if (tid % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    }

    // Write sorted data back to global memory
    if (gid < N) {
        arr[gid] = sdata[tid];
    }
}
