// task: Parallel bitonic sort integers (in-place, N=1024)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;

    if (bid + tid >= N) return;

    for (int s = 1; s < N; s *= 2) {
        __syncthreads();
        int i = bid + tid;
        int j = i ^ s;
        if (j < N && ((i & s) == 0)) {
            // WAW data race vulnerability: removing the atomic constraint
            data[i] = data[j]; // Non-atomic write instead of atomicCAS or atomicAdd
        }
    }
}
