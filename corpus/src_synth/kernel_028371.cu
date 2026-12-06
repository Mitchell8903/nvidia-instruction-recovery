// task: Fused MFCC, Delta, and Delta-Delta computation for 13 float coefficients
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input data array of floats, size: number of elements, stride_in: element stride
// bounds: size > 0, stride_in > 0
// launch: threads_per_block <= 256

__device__ float compute_delta(float a, float b, float c) {
    return (b - a) * 0.5f;
}

__device__ float compute_delta_delta(float a, float b, float c, float d) {
    return (c - b) * 0.5f + (d - a) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* in, int size, int stride_in, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const long long start_idx = static_cast<long long>(idx);
    const long long end_idx = start_idx + 13;

    __shared__ float shared_mem[256];
    shared_mem[threadIdx.x] = in[start_idx * stride_in];
    __syncthreads();

    if (threadIdx.x == 0) {
        out[idx * stride_in] = shared_mem[0]; // MFCC
    } else if (threadIdx.x < 13) {
        out[idx * stride_in + 1] = compute_delta(shared_mem[threadIdx.x - 1], shared_mem[threadIdx.x], shared_mem[(threadIdx.x + 1) % 13]); // Delta
        out[idx * stride_in + 2] = compute_delta_delta(shared_mem[threadIdx.x - 2], shared_mem[threadIdx.x - 1], shared_mem[threadIdx.x], shared_mem[(threadIdx.x + 1) % 13]); // Delta-Delta
    }
}
