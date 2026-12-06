// task: Warp-level sum of pixels in ROI (int, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   roiWidth: width of the region of interest, roiHeight: height of the region of interest, pixelData: pointer to the pixel data, sumOut: output for the sum
// bounds: roiWidth and roiHeight must be multiples of warp size (32)
// launch: gridDim.x * blockDim.x >= roiWidth, gridDim.y * blockDim.y >= roiHeight

__device__ void warpReduce(volatile int* sdata, int tid) {
    if (tid < 16) sdata[tid] += sdata[tid + 16];
    __syncthreads();
    if (tid < 8) sdata[tid] += sdata[tid + 8];
    __syncthreads();
    if (tid < 4) sdata[tid] += sdata[tid + 4];
    __syncthreads();
    if (tid < 2) sdata[tid] += sdata[tid + 2];
    __syncthreads();
    if (tid == 0) sdata[0] += sdata[1];
}

extern "C" __global__ void kernel_entry(int roiWidth, int roiHeight, const int* pixelData, int* sumOut) {
    extern __shared__ int sdata[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= roiWidth || idy >= roiHeight) return;

    sdata[threadIdx.x] = 0;
    __syncthreads();

    int tid = threadIdx.x;
    int offset = 32 * blockIdx.x + blockIdx.y * blockDim.y * roiWidth;
    const int* data = pixelData + offset;

    while (offset + tid < roiWidth * roiHeight) {
        sdata[tid] += data[offset + tid];
        if (tid >= 16) sdata[tid] += sdata[tid - 16];
        __syncthreads();
        if (tid >= 8) sdata[tid] += sdata[tid - 8];
        __syncthreads();
        if (tid >= 4) sdata[tid] += sdata[tid - 4];
        __syncthreads();
        if (tid >= 2) sdata[tid] += sdata[tid - 2];
        if (tid == 1) sdata[0] += sdata[1];
        offset += blockDim.x * blockDim.y;
    }

    __syncthreads();
    if (tid == 0) sdata[0] += sdata[1];

    sumOut[blockIdx.x + blockIdx.y * gridDim.x] = sdata[0];
}
