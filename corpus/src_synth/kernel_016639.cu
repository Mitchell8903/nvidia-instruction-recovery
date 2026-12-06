// task: Process `int` manufacturing defect event, reducing `int` product quality score (atomic_sub).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_eventScores: input array of int manufacturing defect scores
// bounds: gridDim.x * blockDim.x <= number of events
// launch: 1D block, grid size as needed
extern "C" __global__ void kernel_entry(int* d_eventScores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        int n = threadIdx.x % 2; // Introduce divergence
        if (n == 0) {
            atomicSub(&d_eventScores[idx], 1);
        }
        __syncthreads(); // Barrier inside divergent branch
    }
}
