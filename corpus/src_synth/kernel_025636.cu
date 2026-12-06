// task: Sort a list of probabilities (float, warp-level)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* probabilities, int size) {
    __shared__ float s_probabilities[256];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= static_cast<long long>(size)) return;

    s_probabilities[threadIdx.x] = probabilities[tid];
    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && threadIdx.x + stride < blockDim.x) {
            if (s_probabilities[threadIdx.x] < s_probabilities[threadIdx.x + stride]) {
                float temp = s_probabilities[threadIdx.x];
                s_probabilities[threadIdx.x] = s_probabilities[threadIdx.x + stride];
                s_probabilities[threadIdx.x + stride] = temp;
            }
        }
        __syncthreads();
    }

    probabilities[tid] = s_probabilities[threadIdx.x];
}
