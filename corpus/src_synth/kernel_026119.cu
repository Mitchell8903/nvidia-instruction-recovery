// task: Calculate log-evidence using thermodynamic integration (float, sum over states)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input float data array
// bounds: size of data must be a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must equal the size of data

__device__ __forceinline__ float logaddexp(float x, float y) {
    return max(x, y) + log1pf(expf(-fabsf(x - y)));
}

extern "C" __global__ void kernel_entry(const float* __restrict__ data, float* __restrict__ result, int size) {
    __shared__ float shared_data[256];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size) {
        shared_data[threadIdx.x] = data[tid];
    }
    __syncthreads();

    for (long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_data[threadIdx.x] = logaddexp(shared_data[threadIdx.x], shared_data[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[0] += shared_data[0]; // Injected non-atomic write
    }
}
