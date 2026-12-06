// task: Batched Delta coefficients for 13 float MFCCs (window size 2)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mfccs: input MFCCs, each block processes one window of 13 floats
// bounds: mfccs is at least 2 elements per thread block
// launch: grid-stride loop over the blocks
extern "C" __global__ void kernel_entry(float* mfccs) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Bounds check for global memory access
    if (bid * blockDim.x + tid >= 2) {
        return;
    }

    // Shared memory to store MFCC values
    __shared__ float shared_mfccs[13];
    shared_mfccs[tid] = mfccs[bid * blockDim.x + tid];

    // Synchronize threads in the block
    __syncthreads();

    // Calculate Delta coefficients (simplified example)
    if (tid > 0 && tid < 12) {
        float delta = (shared_mfccs[tid + 1] - shared_mfccs[tid - 1]) * 0.5f;
        mfccs[bid * blockDim.x + tid] = delta; // WAW data race here
    }
}
