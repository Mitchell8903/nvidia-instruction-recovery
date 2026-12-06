// task: Compute cumulative product (float) of path returns using a block-level scan.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptr: pointer to input array of floats, n: number of elements in the array
// bounds: n must be a power of two and greater than zero
// launch: grid size: 1 block, block size: n threads per block

__device__ float scan(float* partials, int tid, int n) {
    __shared__ float s_partials[256];

    // Load data into shared memory
    if (tid < n) {
        s_partials[tid] = partials[tid];
    }
    __syncthreads();

    // Perform the scan in shared memory
    for (int stride = 1; stride < n; stride *= 2) {
        int index = tid + stride;
        if (index < n) {
            s_partials[index] *= s_partials[tid];
        }
    }

    // Write the result back to global memory
    partials[tid] = s_partials[n - 1];

    return s_partials[n - 1];
}

extern "C" __global__ void kernel_entry(float* ptr, int n) {
    int tid = threadIdx.x;

    if (tid < n) {
        float result = scan(ptr, tid, n);
        // Swap the order of read and write to introduce WAR data race
        ptr[tid] = result;  // Move this line below the __syncthreads()
    }
}
