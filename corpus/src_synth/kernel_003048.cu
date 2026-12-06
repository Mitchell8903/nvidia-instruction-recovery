// task: Merge per-thread radiance contributions using warp reduction (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   radiances[] - input array of radiance values
// bounds: radiances[] must be a valid pointer with at least num_threads elements
// launch: gridDim.x * blockDim.x == num_threads

extern "C" __global__ void kernel_entry(float* radiances) {
    const int tid = threadIdx.x;
    const int n = blockDim.x;

    // Warp size is 32 for most architectures
    __shared__ float s_radiances[32];

    // Load data into shared memory with bounds check
    if (tid < n) {
        s_radiances[tid] = radiances[tid];
    } else {
        s_radiances[tid] = 0.0f;
    }

    // Remove this syncthreads to introduce a RAW race
    // __syncthreads();

    // Warp reduction
    for (int s = n / 2; s > 31; s >>= 1) {
        if (tid < s) {
            s_radiances[tid] += s_radiances[tid + s];
        }
        __syncthreads();
    }

    // Last warp handles the remaining elements
    if (tid < 32 && tid == n - (n % 32)) {
        s_radiances[0] = s_radiances[tid];
    }
    __syncthreads();

    // Write result back to global memory with bounds check
    if (tid == 0) {
        radiances[0] = s_radiances[0];
    }
}
