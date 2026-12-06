// task: Reduction sum of a 3D tensor across the first dimension
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input 3D tensor with dimensions [N, H, W]
// bounds: N > 0, H > 0, W > 0
// launch: gridDim.x * blockDim.x = N * H * W, blockDim.y = W, blockDim.z = H

__device__ float reduce(float* data, int H, int W) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int hidx = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory
    if (hidx < H && tid < W) {
        sdata[tid] = data[blockIdx.z * H * W + blockIdx.x * H * W + hidx * W + tid];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.y / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Final reductions within each warp
    if (tid < 32) {
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
        }
    }

    __syncthreads();

    // Write result to global memory
    data[blockIdx.z * H * W + blockIdx.x * H * W + hidx] = sdata[0];  // Removed if (tid == 0)
}

extern "C" __global__ void kernel_entry(float* data, int N, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * H * W) {
        reduce(data, H, W);
    }
}
