// task: Counting sort ascending using a single pass with shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warpId = tid / 32;
    const int laneId = tid % 32;

    __shared__ int shared[1024];

    int globalIdx = bid * blockDim.x + tid;
    if (globalIdx < n) {
        shared[laneId] = input[globalIdx];
        if (laneId < 32) { __syncthreads(); } // Divergent barrier

        for (int s = 1; s < warpSize; s <<= 1) {
            int neighbor = laneId ^ s;
            if ((laneId & s) == 0 && neighbor < warpSize) {
                if (shared[laneId] > shared[neighbor]) {
                    int temp = shared[laneId];
                    shared[laneId] = shared[neighbor];
                    shared[neighbor] = temp;
                }
            }
            __syncthreads();
        }

        int pos = bid * blockDim.x + laneId;
        if (pos < n) {
            output[pos] = shared[laneId];
        }
    }
}
