// task: Compute 1D R2C float FFT with shared memory for packed real input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: pointer to input real array, n: size of the input array
// bounds: n is a power of 2
// launch: 1 block with n/2 threads

extern "C" __global__ void kernel_entry(float* in, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    // Load input data into shared memory
    if (gid < n) {
        sdata[tid] = in[gid];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform R2C FFT using shared memory
    int N = n / 2;
    for (int stride = 1; stride < N; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            int i = gid / stride;
            float re = sdata[tid];
            float im = sdata[tid + stride]; // Out-of-bounds read here
            float theta = -2.0f * M_PI * i / n;
            float cosTheta = __cosf(theta);
            float sinTheta = __sinf(theta);
            sdata[tid] = re * cosTheta - im * sinTheta;
            sdata[tid + stride] = re * sinTheta + im * cosTheta;
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (gid < n) {
        in[gid] = sdata[tid];
    }
}
