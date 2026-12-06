// task: Select parents by creating a mating pool using __shfl_up_sync to share best candidate.
// injection_type: safe

#include <cuda_runtime.h>

// args:   candidates: array of candidate scores (float), num_candidates: number of candidates (int)
// bounds: num_candidates is power of 2 and at least 2
// launch: grid size 1, block size equal to num_candidates

extern "C" __global__ void kernel_entry(float* candidates, int num_candidates) {
    int tid = threadIdx.x;
    int half = num_candidates / 2;

    // Shared memory for synchronization
    __shared__ float shared_candidates[32];

    // Load data into shared memory
    shared_candidates[tid] = candidates[tid];
    __syncthreads();

    // Reduce to find the best candidate using __shfl_up_sync
    for (int s = half; s > 0; s >>= 1) {
        if (tid < s) {
            shared_candidates[tid] += __shfl_up_sync(0xFFFFFFFF, shared_candidates[tid + s], s);
        }
        __syncthreads();
    }

    // Write the best candidate back to global memory
    if (tid == 0) {
        candidates[0] = shared_candidates[0];
    }
}
