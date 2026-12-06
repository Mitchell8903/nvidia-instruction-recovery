// task: Global argmin for float column, returning index and value.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - pointer to input array of floats
// bounds: N >= 1
// launch: blockDim.x >= 1, gridDim.x * blockDim.x == N

__device__ float atomic_min(float* val, int* idx, float new_val, int new_idx) {
    float old_val = *val;
    int old_idx = *idx;
    if (new_val < old_val) {
        *val = new_val;
        *idx = new_idx;
    }
    return old_val;
}

extern "C" __global__ void kernel_entry(const float* data, float* min_val, int* min_idx, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float local_min = data[idx];
    int local_min_idx = idx;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            if (data[idx + stride] < local_min) {
                local_min = data[idx + stride];
                local_min_idx = idx + stride;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    atomic_min(min_val, min_idx, local_min, local_min_idx);
}
