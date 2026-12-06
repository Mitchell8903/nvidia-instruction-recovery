// task: Calculate the cost function for route optimization (float)
// injection_type: waw_data_race

// args:   data: pointer to float data, n: int number of elements
// bounds: n > 0
// launch: grid stride loop with shared memory

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* data, int n, float* result) {
    extern __shared__ float shared_data[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        shared_data[threadIdx.x] = data[index];
    } else {
        shared_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    float local_cost = 0.0f;
    for (long long i = index; i < n; i += stride) {
        local_cost += square(shared_data[threadIdx.x] - shared_data[(threadIdx.x + 1) % blockDim.x]);
    }

    __syncthreads();
    // Injected WAW race: Remove the if guard
    atomicAdd(result, local_cost);
}
