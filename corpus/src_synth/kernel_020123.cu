// task: Compute RMSD between two crystal structures (float, reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1, p2 - pointers to float arrays representing coordinates of two crystal structures
// bounds: p1 and p2 must be of equal length and at least 4 elements long
// launch: grid size should match block size

extern "C" __global__ void kernel_entry(float* p1, float* p2) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 4) return;

    extern __shared__ float sharedMem[];
    float diff = p1[index] - p2[index];
    sharedMem[threadIdx.x] = diff * diff;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedMem[threadIdx.x] += sharedMem[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float localSum = sharedMem[0];
        int stride = blockDim.x;
        while (stride > 1) {
            stride >>= 1;
            extern __shared__ float partialSums[];
            partialSums[threadIdx.x] = (threadIdx.x < stride) ? sharedMem[threadIdx.x + stride] : 0.0f;
            __syncthreads();
            if (threadIdx.x < stride) {
                localSum += partialSums[threadIdx.x];
            }
        }
        if (index == 0) {
            p1[0] = sqrt(localSum / (gridDim.x * blockDim.x * 4.0f));
        }
    }
}
