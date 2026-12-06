// task: Search `float` array for first element using `__match_any_sync` for cross-lane comparison
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *data, int *result) {
    int tid = threadIdx.x;
    int lane = tid % warpSize;

    // Load data into shared memory
    __shared__ float s_data[32];
    s_data[lane] = (tid < blockDim.x) ? data[tid] : 0.0f;
    __syncthreads();

    // Perform cross-lane comparison using __match_any_sync
    bool match = __any_sync(0xFFFFFFFF, s_data[lane] == s_data[1]); // OOB READ: access s_data[1]

    // Reduce across warp to determine if any lane found a match
    int mask = __ballot_sync(0xFFFFFFFF, match);
    int warp_id = tid / warpSize;
    __shared__ int s_result[32];
    s_result[warp_id] = 0;
    __syncthreads();

    // Reduce across warps to determine if any warp found a match
    if (lane == 0) {
        s_result[warp_id] = mask > 0;
    }
    __syncthreads();

    int global_match = 0;
    if (warp_id == 0) {
        for (int i = 1; i < blockDim.x / warpSize; ++i) {
            global_match |= s_result[i];
        }
    }

    // Write the result back to global memory
    if (tid == 0 && global_match > 0) {
        *result = 1;
    } else {
        *result = 0;
    }
}
