// task: Filter track candidates based on minimum hit count (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   minHits: Minimum number of hits required for a candidate
// bounds: gridIdx and blockIdx are valid, shared memory size is sufficient
// launch: Grid-stride loop over candidates
extern "C" __global__ void kernel_entry(int* candidates, int* hitCounts, int numCandidates, int minHits) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numCandidates) return;

    // Load candidate hit count
    int hitCount = hitCounts[tid];

    // Shared memory for synchronization
    __shared__ int sharedData[1];
    sharedData[0] = 0; // Initialize to zero

    // Synchronize all threads to ensure initialization is complete
    __syncthreads();

    if (hitCount >= minHits) {
        // Atomically increment the number of valid candidates in shared memory
        atomicAdd(&sharedData[1], 1); // Out-of-bounds write here
    }

    // Synchronize again before reading shared data
    __syncthreads();

    // Write back the result to global memory if it's a valid candidate
    if (sharedData[0] > 0) {
        candidates[tid] = 1;
    } else {
        candidates[tid] = 0;
    }
}
