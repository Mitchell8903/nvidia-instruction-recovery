// task: Find minimum absolute value in sparse matrix (COO, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to the values of the COO matrix
// bounds: rows and cols are dimensions of the full matrix
// launch: minimum block size is 1x1, maximum depends on device capabilities

extern "C" __global__ void kernel_entry(const double* data, long long non_zeros, int rows, int cols) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= non_zeros) return;

    double min_val = fabs(data[global_id]);
    for (long long i = 1; i <= rows * cols; ++i) { // Shifted write index by +1
        __syncthreads();
        if (global_id + i < non_zeros) {
            min_val = fmin(min_val, fabs(data[global_id + i]));
        }
        __syncthreads();
    }

    // Reduce minimum value across threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            min_val = fmin(min_val, __shfl_down_sync(0xFFFFFFFF, min_val, stride));
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Store result in shared memory or global memory as needed
        extern __shared__ double shared_min[];
        shared_min[threadIdx.x] = min_val;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                shared_min[threadIdx.x] = fmin(shared_min[threadIdx.x], shared_min[threadIdx.x + stride]);
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            // Output or further reduction can be done here
        }
    }
}
