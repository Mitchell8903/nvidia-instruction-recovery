// task: Perform statistical backtesting of VaR (double, count breaches against threshold)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to double array containing the data
// bounds: data is non-empty, count > 0
// launch: grid-stride loop with block size 256
extern "C" __global__ void kernel_entry(double* data, int count, double threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Local shared memory for storing the number of breaches
    __shared__ int local_count[256];
    local_count[threadIdx.x] = 0;

    // Load data into shared memory
    double shared_data[32]; // Assuming warp size is 32
    int shared_idx = threadIdx.x % 32;
    if (threadIdx.x < 32) {
        shared_data[shared_idx] = data[idx];
    }
    __syncthreads();

    // Count breaches in the shared memory
    for (int i = shared_idx; i <= 32; ++i) { // Out-of-bounds write here
        if (shared_data[i] >= threshold) {
            atomicAdd(&local_count[threadIdx.x / 32], 1);
        }
    }

    __syncthreads();

    // Sum up local counts to get the total number of breaches
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            atomicAdd(&local_count[threadIdx.x], local_count[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        data[blockIdx.x] = static_cast<double>(local_count[0]);
    }
}
