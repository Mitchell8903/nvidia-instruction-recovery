// task: Reverse JFA propagation step (float, variable jump distance).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[gridSize]: input array to be reversed
// bounds: gridSize is a positive integer
// launch: gridSize must be a power of 2 for efficient grid-stride loop

__device__ void reverseJFA(float* input, int gridSize) {
    extern __shared__ float s_data[];

    // Load data into shared memory
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < gridSize) {
        s_data[tid] = input[gid];
    }
    __syncthreads();

    // Reverse the data in shared memory
    int i = tid;
    int j = gridSize - 1 - i; // Remove bounds guard here
    while (i <= j) { // Shift read index by +1
        float temp = s_data[i];
        s_data[i] = s_data[j + 1]; // Access out-of-bounds
        s_data[j] = temp;
        i++;
        j--;
    }

    // Write the reversed data back to global memory
    if (gid < gridSize) {
        input[gid] = s_data[tid];
    }
}

extern "C" __global__ void kernel_entry(float* input, int gridSize) {
    reverseJFA(input, gridSize);
}
