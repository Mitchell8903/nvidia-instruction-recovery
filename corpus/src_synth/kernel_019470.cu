// task: SGM path aggregation with warp-level scan for minimum (float, one direction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input: input array of float values
// bounds: d_input is a 1D array, accessed using index i
// launch: threads per block = warp size (32), grid size varies based on the number of elements in d_input

__device__ float warp_reduce_min(float val) {
    for (int s = 16; s > 0; s >>= 1) {
        __syncthreads();
        if (s >= 1) {
            float temp = __shfl_down_sync(0xFFFFFFFF, val, s);
            if (temp < val) {
                val = temp;
            }
        }
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* d_input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = (idx < gridDim.x * blockDim.x - 1) ? d_input[idx] : 0.0f; // oob read
    __syncthreads();

    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = fmin(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads();
    }

    float min_val = warp_reduce_min(s_data[threadIdx.x]);
    if (threadIdx.x == 0) {
        d_input[blockIdx.x] = min_val;
    }
}
