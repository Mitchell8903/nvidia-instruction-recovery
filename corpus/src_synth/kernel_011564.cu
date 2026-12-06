// task: Reduction of 3D float volume to a 1D sum
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_vol - input 3D volume
// bounds: in_vol dimensions are multiples of blockDim.x * blockDim.y * blockDim.z
// launch: gridDim.x = (in_x + blockDim.x - 1) / blockDim.x, gridDim.y = (in_y + blockDim.y - 1) / blockDim.y, gridDim.z = (in_z + blockDim.z - 1) / blockDim.z

__device__ float reduce_block(float* in_vol, int idx) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < blockDim.x ? in_vol[idx * blockDim.x + i] : 0.0f);
    // Removed __syncthreads() here to introduce the race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* in_vol, float* out_sum, int in_x, int in_y, int in_z) {
    __shared__ float sdata[256];
    int idx = blockIdx.x * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z;
    if (idx >= in_y * in_z) return;

    float partial_sum = 0.0f;
    for (int i = threadIdx.x; i < in_x; i += blockDim.x) {
        partial_sum += reduce_block(in_vol, idx * in_x + i);
    }
    sdata[threadIdx.x] = partial_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tid = blockIdx.x * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z;
        if (tid < in_y * in_z) out_sum[tid] = sdata[0];
    }
}
