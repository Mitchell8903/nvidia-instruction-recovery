// task: K-Core iteration for int core numbers
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array, N: size of the array, K: core number to iterate
// bounds: N > 0, K > 0
// launch: grid-stride loop, variable block size

extern "C" __global__ void kernel_entry(int* data, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    for (int k = 0; k < K; ++k) {
        // Introduce a race by removing the syncthreads barrier
        if (data[idx] > 0) {
            data[idx]--;
        }
    }
}
