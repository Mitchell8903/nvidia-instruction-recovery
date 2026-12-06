// task: Compute cumulative product (double) of path returns using a block-level scan.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input array of doubles
//         n    - number of elements in the array
// bounds: data must be non-null, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ double block_scan(double* data, int tid) {
    __shared__ double s_data[256];
    s_data[tid] = (tid < blockDim.x) ? data[tid] : 1.0;
    // Removed the synchronization barrier here to introduce a race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] *= s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[blockDim.x - 1] = s_data[0];
    }
    __syncthreads();

    for (int s = 1; s < blockDim.x; s <<= 1) {
        int index = tid + s;
        if (index < blockDim.x) {
            s_data[index] *= s_data[tid];
        }
        // Removed the synchronization barrier here to introduce a race
        __syncthreads();
    }

    return s_data[tid];
}

extern "C" __global__ void kernel_entry(double* data, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        double result = block_scan(data, gid);
        if (tid == 0) {
            data[gid] = result;
        }
    }

    __syncthreads();
}
