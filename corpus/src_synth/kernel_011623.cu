// task: Reduction for max element in int array, where elements are stored in SoA
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int* max_val, int n) {
    extern __shared__ int shared_max[];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int local_id = threadIdx.x;

    if (global_id < n) {
        // Injected WAW race by removing the atomic operation
        shared_max[local_id] = data[global_id];
    } else {
        shared_max[local_id] = INT_MIN;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (local_id < s && local_id + s < blockDim.x) {
            // Injected WAW race by removing the atomic operation
            shared_max[local_id] = max(shared_max[local_id], shared_max[local_id + s]);
        }
        __syncthreads();
    }

    if (local_id == 0) {
        max_val[blockIdx.x] = shared_max[0];
    }
}
