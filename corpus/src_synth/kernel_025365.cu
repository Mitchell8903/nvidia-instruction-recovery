// task: Aggregate Random Forest predictions by majority vote (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of int values representing votes
// bounds: data points must be in [0, num_classes), num_votes > 0
// launch: grid-stride loop required

__device__ int majority_vote(const int* data, long long num_votes) {
    __shared__ int shared_data[256];
    int index = threadIdx.x;
    if (index < num_votes) {
        shared_data[index] = data[index];
    }
    __syncthreads();

    int count[256] = {0};
    for (int i = 0; i < 256; ++i) {
        int vote = shared_data[i];
        if (vote >= 0 && vote < num_votes) {
            // Vulnerability: atomicAdd replaced with non-atomic write
            count[vote] += 1;
        }
    }

    __syncthreads();
    int max_count = 0;
    int result = -1;
    for (int i = 0; i < 256; ++i) {
        if (count[i] > max_count) {
            max_count = count[i];
            result = i;
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(const int* data, int num_votes, int* output) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < num_votes) {
        output[global_idx] = majority_vote(data + global_idx, num_votes);
    }
}
