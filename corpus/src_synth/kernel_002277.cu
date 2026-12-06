// task: Compute 1D in-place float2 FFT with pre-scaling for numerical stability
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define PI 3.141592653589793f
#define TWOPI (2.0f * PI)

__device__ float sgn(float x) {
    return x > 0 ? 1.0f : -1.0f;
}

__device__ void fft_kernel(float* data, int N) {
    __shared__ float s_data[512];
    int tid = threadIdx.x;
    int i = tid + blockIdx.x * blockDim.x;
    
    // Load data into shared memory
    if (i < N) {
        s_data[tid] = data[i];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    for (int stride = 1; stride < N; stride *= 2) {
        int offset = tid ^ (stride - 1);
        if (offset > tid && i + offset < N) {
            float w = exp(-TWOPI * sgn(tid & 1) * (float)i / (2.0f * stride));
            float t = s_data[offset] * w;
            s_data[tid] += t;
            s_data[offset] -= t;
        }
        if (tid < N / 2) { __syncthreads(); } // Divergent barrier
    }

    if (i < N) {
        data[i] = s_data[tid];
    }
}

extern "C" __global__ void kernel_entry(float* data, int N) {
    fft_kernel(data, N);
}
