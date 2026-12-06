// task: Aggregate `double` precision averages for `int` state variables from per-block reductions using `grid_group`.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   states - input array of int state variables
// bounds: states is valid for the full extent of the block
// launch: one block per grid, threads equal to blockDim.x

__device__ double reduceBlock(const int* states, const int count) {
    extern __shared__ int sharedStates[];
    int tid = threadIdx.x;
    int i = tid;

    // Load data into shared memory
    if (i <= count) {  // Out-of-bounds read vulnerability introduced here
        sharedStates[i] = states[i];
    } else {
        sharedStates[i] = 0;
    }
    __syncthreads();

    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s) {
            sharedStates[i] += sharedStates[i + s];
        }
        __syncthreads();
    }

    return static_cast<double>(sharedStates[0]);
}

extern "C" __global__ void kernel_entry(double* averages, const int* states, const int count) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Each block reduces its portion of the input
    double localSum = reduceBlock(states + bid * count, count);

    // Use grid_group for final reduction across blocks
    if (tid == 0) {
        averages[bid] = localSum / static_cast<double>(count);
    }
}
