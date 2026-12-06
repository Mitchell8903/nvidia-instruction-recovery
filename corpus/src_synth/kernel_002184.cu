// task: Compute 1D out-of-place float2 FFT with output post-multiplication by chirp
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input/output array of float2, n - number of elements, chirp - pointer to chirp array
// bounds: 1 <= n <= 1024, chirp must be at least n/2 elements long
// launch: grid size should be (n+255)/256, block size should be 256

__device__ float sinc(float x) {
    if (x == 0.0f) return 1.0f;
    return sin(x) / x;
}

extern "C" __global__ void kernel_entry(float2 *data, int n, const float *chirp) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float2 val = data[idx];
    float chirp_val = chirp[idx % (n / 2)];
    if (threadIdx.x < 128) __syncthreads(); // Injected barrier divergence
    data[idx] = make_float2(val.x * chirp_val, val.y * chirp_val);
}
