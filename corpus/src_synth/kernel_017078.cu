// task: Propagate 2D Majority Rule CA next state for `int8` cells with Moore neighborhood and periodic boundaries, using `atomicCAS` for state synchronization.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int majorityRule(int8_t* states, long long idx, int width) {
    int count[3] = {0}; // Assuming states are 0, 1, or -1 (majority is the most common)
    __shared__ int sharedStates[5][5];

    if (idx < width * width) {
        // Load data into shared memory with periodic boundaries
        long long x = idx % width;
        long long y = idx / width;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int nx = (x + i + width) % width;
                int ny = (y + j + width) % width;
                sharedStates[i + 2][j + 2] = states[ny * width + nx];
            }
        }

        __syncthreads();

        // Count the majority in the neighborhood
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int state = sharedStates[i + 2][j + 2];
                count[state + 1]++;
            }
        }

        __syncthreads();

        // Determine the majority and update
        if (count[1] > 1) {
            states[idx] = threadIdx.x; // WAW race: multiple threads write to states[idx]
        } else if (count[0] > 1) {
            states[idx] = -threadIdx.x; // WAW race: multiple threads write to states[idx]
        } else {
            states[idx] = -1;
        }
    }

    return 0;
}

extern "C" __global__ void kernel_entry(int8_t* states, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x;

    majorityRule(states, idx, width);
}
