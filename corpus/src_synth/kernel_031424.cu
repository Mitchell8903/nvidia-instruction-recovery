// task: Compute average porosity of reservoir (float, global reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   porosity: float pointer to the input array
// bounds: porosity array size is divisible by blockDim.x
// launch: threadsPerBlock should be a power of 2

__device__ __forceinline__ float average(float partialSum, int numElements) {
    return partialSum / numElements;
}

extern "C" __global__ void kernel_entry(const float* porosity, float* result, int size) {
    extern __shared__ float s_data[];

    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        s_data[threadIdx.x] = porosity[index];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, s_data[0]);
    }
}
