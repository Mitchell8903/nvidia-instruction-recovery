// task: Filter outliers from 2D path using moving median (float, shared memory).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* points - input points, x and y values interleaved, points[2*i], points[2*i+1]
// bounds: len is even, points array size is at least (len + 5)
// launch: gridDim.x = (len + 49) / 50; blockDim.x = 50

__device__ float median(float a, float b, float c) {
    if (a < b) {
        if (b < c)
            return b;
        else if (a > c)
            return a;
        else
            return c;
    } else {
        if (a < c)
            return a;
        else if (b > c)
            return b;
        else
            return c;
    }
}

extern "C" __global__ void kernel_entry(float* points, int len) {
    extern __shared__ float shared[];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = threadIdx.x;

    if (idx < len) {
        shared[offset] = points[2 * idx];
        shared[offset + blockDim.x] = points[2 * idx + 1];
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (offset < s && offset + s < blockDim.x) {
            float x = median(shared[offset], shared[offset + s], shared[offset + s * 2]);
            float y = median(shared[offset + blockDim.x], shared[offset + s + blockDim.x],
                            shared[offset + s * 2 + blockDim.x]);
            shared[offset] = x;
            shared[offset + blockDim.x] = y;
        }
        __syncthreads();
    }

    if (idx < len) {
        points[2 * idx] = shared[0];
        points[2 * idx + 1] = shared[blockDim.x]; // Out-of-bounds read here
    }
}
