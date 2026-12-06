// task: Community Detection Label Propagation vote accumulation (int votes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int *votes - input array of votes
// bounds: votes is allocated and initialized to 0 for all elements
// launch: grid-stride loop, each thread handles one vote

__device__ void accumulate_votes(int *votes, int vote_value) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < sizeof(votes) / sizeof(int)) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        votes[tid] += vote_value;
    }
}

extern "C" __global__ void kernel_entry(int *votes, int vote_value) {
    accumulate_votes(votes, vote_value);
}
