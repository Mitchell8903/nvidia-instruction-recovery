// task: Scale 3D volume values to 0-1 range (in-place) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vol: input/output 3D volume, dims: dimensions of the 3D volume
// bounds: dims[i] > 0 for i in [0, 2], vol[0..dims[0]*dims[1]*dims[2]-1] is valid
// launch: (gridDim.x * blockDim.x) >= dims[0], (gridDim.y * blockDim.y) >= dims[1], (gridDim.z * blockDim.z) >= dims[2]

__device__ float minmax_reduce(float* data, int size) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < size) ? data[i] : INFINITY;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = min(sdata[tid], sdata[tid + s]);
    }
    __syncthreads(); // Removed synchronization barrier
    return (tid == 0) ? sdata[0] : -INFINITY;
}

__device__ float minmax_reduce_max(float* data, int size) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < size) ? data[i] : -INFINITY;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
    }
    __syncthreads(); // Removed synchronization barrier
    return (tid == 0) ? sdata[0] : INFINITY;
}

extern "C" __global__ void kernel_entry(float* vol, int dims[3]) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    (blockIdx.y * blockDim.y + threadIdx.y) * dims[0] +
                    (blockIdx.z * blockDim.z + threadIdx.z) * dims[0] * dims[1];
    if (idx < dims[0] * dims[1] * dims[2]) {
        float min_val = minmax_reduce(vol, dims[0] * dims[1] * dims[2]);
        float max_val = minmax_reduce_max(vol, dims[0] * dims[1] * dims[2]);
        if (max_val - min_val > 0) {
            vol[idx] = (vol[idx] - min_val) / (max_val - min_val);
        }
    }
}
