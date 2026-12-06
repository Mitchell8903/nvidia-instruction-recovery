// task: Perform 3D min reduction of surface pressure over global grid using cooperative groups (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: double* - Pointer to input data on device, size is [gridDim.x * blockDim.x]
// bounds: None, assumes input size is multiple of blockDim.x
// launch: gridDim.x * blockDim.x threads, any blockDim.x

__device__ __forceinline__ double warp_reduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmin(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(const double* input, double* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double sum = input[idx];
    for (int stride = blockDim.x; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sum = fmin(sum, __shfl_down_sync(0xFFFFFFFF, input[idx + stride], stride));
        }
        // Removed the missing __syncthreads()
    }

    int warpSize = 32;
    if ((idx / warpSize) % 2 == 0) {
        output[blockIdx.x] = sum;
        idx += blockDim.x * gridDim.x;
        if (idx >= size) return;

        sum = input[idx];
        for (int stride = blockDim.x; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                sum = fmin(sum, __shfl_down_sync(0xFFFFFFFF, input[idx + stride], stride));
            }
            // Removed the misplaced __syncthreads()
        }

        warp_reduce(output[blockIdx.x]);
    }

    __syncthreads();
    if (threadIdx.x == 0) output[0] = fmin(output[0], __shfl_sync(0xFFFFFFFF, output[0], 1));
}
