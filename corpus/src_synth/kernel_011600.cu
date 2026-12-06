// task: Reduction to find first element in a 1D int array that is divisible by N
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of integers; n: divisor; result: output variable to store index of first element divisible by n, -1 if none found
// bounds: input must be non-empty
// launch: grid stride loop with dynamic shared memory

__device__ int warp_reduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* input, const int n, int* result) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= blockDim.x * gridDim.x) return;

    shared[tid] = -1; // Initialize to -1
    if (input[i] % n == 0) {
        shared[tid] = i;
    }

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] = warp_reduce(shared[2 * tid]);
        }
        __syncthreads();
    }

    int lane = threadIdx.x % warpSize;
    if (lane <= 31) {
        shared[tid] = warp_reduce(shared[tid]);
    }

    // Removed the sync to introduce WAR race
    // __syncthreads();

    if (tid == 0 && shared[0] != -1) {
        *result = shared[0];
    } else {
        *result = -1;
    }
}
