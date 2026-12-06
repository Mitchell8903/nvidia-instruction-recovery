// task: Quadratic probing compute average value (float val)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n, float* result) {
    extern __shared__ float shared_data[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = gridDim.x * blockIdx.x + threadIdx.x;

    if (gid <= n) { // Out-of-bounds READ introduced here
        shared_data[tid] = data[gid];
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        sum += shared_data[i] * shared_data[i];
    }

    __syncthreads();

    if (tid == 0) {
        result[bid] = sum / n;
    }
}
