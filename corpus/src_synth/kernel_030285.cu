// task: FDTD 3D E-field update using __shfl_down_sync for reduction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Ex[] - float array representing x-component of electric field
// bounds: N is the size of the 1D component of the E-field
// launch: gridDim.x = N / blockDim.x + (N % blockDim.x != 0)

__device__ float reduction(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* Ex, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = Ex[idx];
    __syncthreads();

    // Reduce within block using __shfl_down_sync
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] = reduction(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (idx == 0) {
        Ex[idx] = sdata[0];
    }
}
