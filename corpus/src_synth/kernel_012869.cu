// task: Global min reduction of float vector using warp shuffle intrinsics
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input float vector, N - number of elements in the vector
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, int N) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0.0f; // Initialize with zero for out-of-bounds threads
    }

    // Reduction using warp shuffle intrinsics
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        A[blockIdx.x] = sdata[0];
    }
}
