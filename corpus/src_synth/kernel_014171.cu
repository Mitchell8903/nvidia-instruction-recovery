// task: 1D forward Sym4 DWT on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input data array
// bounds: in_data size is a power of two
// launch: grid stride loop, equal number of threads per block

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long N = 1LL << ((int)(log2f((float)blockIdx.x * blockDim.x)));
    long long step = N >> 2;

    __shared__ float shared[16];
    if (idx < N) {
        shared[threadIdx.x] = in_data[idx];
    }
    __syncthreads();

    for (long long s = step; s > 0; s >>= 2) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
            shared[threadIdx.x] -= shared[threadIdx.x + s * 2];
            shared[threadIdx.x] *= shared[threadIdx.x + s * 3];
            shared[threadIdx.x] /= shared[threadIdx.x + s * 4];
        }
        __syncthreads();
    }

    if (idx < N) {
        out_data[idx] = shared[threadIdx.x];
    }
}
