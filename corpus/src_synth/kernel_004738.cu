// task: Sort `int` array based on absolute difference from a target value (e.g., |x - 50|)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_array - input array to sort; n - number of elements; target - target value for comparison
// bounds: 1 <= n <= maxGridDim.x * blockDim.x
// launch: n must be divisible by blockDim.x

__device__ int absoluteDifference(int x, int target) {
    return abs(x - target);
}

extern "C" __global__ void kernel_entry(int* d_array, int n, int target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load data into shared memory
    extern __shared__ int shared_data[];
    int lane = threadIdx.x % warpSize;
    int smem_idx = threadIdx.x;
    shared_data[smem_idx] = d_array[idx];
    __syncthreads();

    // Sort within the warp
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (lane < s) {
            int other = smem_idx + s;
            if (absoluteDifference(shared_data[other], target) < absoluteDifference(shared_data[smem_idx], target)) {
                shared_data[smem_idx] = shared_data[other]; // WAW race here
            }
        }
        __syncthreads();
    }

    // Store sorted data back to global memory
    d_array[idx] = shared_data[smem_idx];
}
