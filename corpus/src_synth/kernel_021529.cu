// task: Evaluate float salp fitness using a benchmark function like Griewank
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input float array, size - number of elements
// bounds: size > 0
// launch: grid-stride loop with shared memory

extern "C" __global__ void kernel_entry(float* data, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Shared memory for partial sum
    __shared__ float sdata[128];
    float local_sum = 0.0f;
    int tid = threadIdx.x;
    int i = idx;

    while (i < size) {
        local_sum += data[i];
        i += blockDim.x * gridDim.x;
    }

    // Reduce to shared memory
    sdata[tid] = local_sum;

    // Swap the order of the following two lines to introduce WAR
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory from thread 0
    if (tid == 0) {
        data[idx / blockDim.x] = sdata[0];
    }
}
