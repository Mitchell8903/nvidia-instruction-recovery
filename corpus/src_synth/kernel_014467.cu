// task: 1D inverse Db4 DWT with shared memory and cooperative group synchronization (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define N 256

__device__ float db4_filter[8] = {0.03517, -0.25979, 0.80689, -0.51525, 0.0, 0.51525, -0.80689, 0.25979};

__device__ float db4_idwt(float x0, float x1, float x2, float x3) {
    return (x0 + db4_filter[0] * x1 + db4_filter[1] * x2 + db4_filter[2] * x3 +
            db4_filter[3] * x2 - db4_filter[5] * x1 - db4_filter[6] * x0) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < width) {
        sdata[tid] = input[gid];
        __syncthreads();
    }

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid % 2 == 0) { // Introduce barrier divergence
            sdata[tid] = db4_idwt(sdata[tid], sdata[tid + stride], sdata[tid + 2 * stride], sdata[tid + 3 * stride]);
        }
        __syncthreads();
    }

    if (gid < width / 4) {
        output[gid] = sdata[gid];
    }
}
