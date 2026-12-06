// task: Perform 3D sum reduction of total precipitation over an entire simulation domain (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   precip_data: pointer to precipitation data (input, float)
// bounds: gridDim.x * blockDim.x = number of elements in precip_data
// launch: 1D grid and block size for element-wise reduction

__device__ float reduce3D(float* sharedMem, int tid) {
    if (tid < blockDim.x / 2) sharedMem[tid] += sharedMem[tid + blockDim.x / 2];
    __syncthreads();
    if (tid < blockDim.x / 4) sharedMem[tid] += sharedMem[tid + blockDim.x / 4];
    __syncthreads();
    if (tid < blockDim.x / 8) sharedMem[tid] += sharedMem[tid + blockDim.x / 8];
    __syncthreads();
    if (tid < blockDim.x / 16) sharedMem[tid] += sharedMem[tid + blockDim.x / 16];
    return sharedMem[0];
}

extern "C" __global__ void kernel_entry(float* precip_data, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < blockDim.x) {
        sdata[tid] = precip_data[index];
    } else {
        sdata[tid] = 0.0f;
    }

    float sum = reduce3D(sdata, tid);

    if (tid == 0) {
        atomicAdd(result, sum);
    }
}
