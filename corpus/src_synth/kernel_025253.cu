// task: General: Compute L2 distance for sparse float vectors (dot product of non-zeros)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - pointer to first vector, y - pointer to second vector, n - number of elements in each vector
// bounds: 0 <= n < 2^31
// launch: grid-stride loop with block size (Bx, By) and grid size (Gx, Gy)
extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Change this to remove the bounds guard
    if (idx <= n) return;

    float sum = 0.0f;
    for (; idx < n; idx += gridDim.x * blockDim.x) {
        float dx = x[idx] - y[idx];
        sum += dx * dx;
    }

    __syncthreads();
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) x[blockIdx.x] = sdata[0];
}
