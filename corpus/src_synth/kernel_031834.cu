// task: Apply NS model rules in sequence for a 1D road array (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* road, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int i = 0; i < N - 1; ++i) {
        if (road[i] == 1 && road[i + 1] == 0) {
            road[i + 1] = 1;
        }
    }

    __syncthreads();
}
