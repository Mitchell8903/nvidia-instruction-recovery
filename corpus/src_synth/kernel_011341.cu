// task: Sum reduction of 1D double array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in - input array to reduce, N - number of elements in the array, d_out - output result
// bounds: N must be a power of two
// launch: gridDim.x * blockDim.x = N

__device__ double add(double a, double b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(double* d_in, int N, double* d_out) {
    extern __shared__ double s_data[];

    long long tid = threadIdx.x * blockDim.y + threadIdx.y;
    long long i = tid;

    // Load data into shared memory
    if (i <= N) {  // Out-of-bounds write: remove '<'
        s_data[tid] = d_in[i];
    } else {
        s_data[tid] = 0.0;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = add(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        d_out[blockIdx.x] = s_data[0];
    }
}
