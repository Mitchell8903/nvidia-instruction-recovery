// task: Compute 2D `float` horizontal advection of momentum using a conservative scheme.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   srcMomentum: input 2D momentum array, dT: time step, dx: grid spacing in x-direction
// bounds: srcMomentum is at least (width + 2) x height, width and height are positive integers
// launch: width * height threads per block

__device__ float conservativeAdvection(float uLeft, float uCurrent, float uRight, float dT, float dx) {
    return (uLeft - uCurrent) * dT / dx + uCurrent;
}

extern "C" __global__ void kernel_entry(float* srcMomentum, float* dstMomentum, int width, int height, float dT, float dx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= 0 && idx < width && idy >= 0 && idy < height) {
        int index = idy * (width + 2) + idx;
        float uLeft = srcMomentum[index - 1];
        float uCurrent = srcMomentum[index];
        float uRight = srcMomentum[index + 1];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        dstMomentum[index] = conservativeAdvection(uLeft, uCurrent, uRight, dT, dx);
    }
}
