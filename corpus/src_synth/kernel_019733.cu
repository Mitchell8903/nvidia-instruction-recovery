// task: Accumulate JtJ block for camera parameters in Hessian matrix (double, shared memory, atomic update).
// injection_type: oob_write

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 128

__device__ void accumulateJtJ(double* JtJ, const double* J, int d) {
    __shared__ double shared_JtJ[SHARED_MEM_SIZE];

    int i = threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < SHARED_MEM_SIZE && j <= d) { // Modify this line
        shared_JtJ[i] = J[j];
    } else {
        shared_JtJ[i] = 0.0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (i < s && i + s < SHARED_MEM_SIZE) {
            shared_JtJ[i] += shared_JtJ[i + s];
        }
        __syncthreads();
    }

    if (i == 0) {
        atomicAdd(&JtJ[j * d + j], shared_JtJ[0]);
    }
}

extern "C" __global__ void kernel_entry(double* JtJ, const double* J, int d, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < w && j < h) {
        accumulateJtJ(JtJ, J + i * h + j, d);
    }
}
