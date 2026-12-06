// task: Aggregate K-NN class votes (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* votes, int* results, int voteCount, int k) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = blockIdx.y * blockDim.y;

    if (tid >= voteCount) return;

    int resultIndex = offset + tid;
    __shared__ int sharedVotes[256];

    sharedVotes[threadIdx.x] = votes[tid];
    __syncthreads();

    int count = 0;
    for (int i = 0; i < k && i < 256; ++i) {
        if (threadIdx.x + i >= voteCount) break;
        if (sharedVotes[i] == sharedVotes[threadIdx.x]) {
            ++count;
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        results[resultIndex + 1] = count; // Out-of-bounds write
    }
}
