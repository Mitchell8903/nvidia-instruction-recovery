// task: Calculate throughput rate (float, units per hour, reduction).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float array, size - number of elements in the array, output - output float pointer to store the result
// bounds: size > 0
// launch: grid-stride loop with dynamic parallelism

__device__ __forceinline__ float calculate_throughput(const float* data, int index) {
    return data[index];
}

extern "C" __global__ void kernel_entry(float* data, int size, float* output) {
    extern __shared__ float shared[];
    const int idx = threadIdx.x;
    const int stride = blockDim.x;

    if (idx < size) {
        shared[idx] = calculate_throughput(data, idx);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s && idx + s < size) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        output[blockIdx.x] = shared[0];
    }
}
