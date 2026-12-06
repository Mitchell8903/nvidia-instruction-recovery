// task: Compute IyIt product (float, Iy*It)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float computeIyIt(float*Iy, float*It, int idx) {
    return Iy[idx] * It[idx];
}

extern "C" __global__ void kernel_entry(float* Iy, float* It, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected oob_write vulnerability
        output[idx] = computeIyIt(Iy, It, idx);
    }
}
