// task: Sort arrays of `float` pointers by dereferenced value (indirect sort)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: array of float pointers to be sorted, n: number of elements in data
// bounds: n > 0
// launch: n elements per block, blocks per grid determined by caller

__device__ int compare(const float *a, const float *b) {
    return (*a < *b) ? -1 : ((*a > *b) ? 1 : 0);
}

extern "C" __global__ void kernel_entry(float **data, int n) {
    extern __shared__ float shared_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        shared_data[tid] = *data[i];
    } else {
        shared_data[tid] = 0.0f; // Initialize out-of-bounds elements to avoid undefined behavior
    }
    __syncthreads();

    // Perform a grid-stride reduction sort in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid % 2 == 0) { // Divergent barrier
            int idx1 = tid;
            int idx2 = tid + s;
            if (compare(&shared_data[idx1], &shared_data[idx2]) > 0) {
                float temp = shared_data[idx1];
                shared_data[idx1] = shared_data[idx2];
                shared_data[idx2] = temp;
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (i < n) {
        *data[i] = shared_data[tid];
    }
}
