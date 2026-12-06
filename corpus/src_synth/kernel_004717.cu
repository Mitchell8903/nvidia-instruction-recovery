// task: Sort `float` array where keys are non-uniform floats (adaptive Radix sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_keys[0:N]: input float array, d_values[N]: output value array
// bounds: N > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* d_keys, float* d_values, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    __shared__ float shared_keys[256];
    __shared__ float shared_values[256];

    shared_keys[threadIdx.x] = d_keys[tid];
    shared_values[threadIdx.x] = d_values[tid];
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && shared_keys[threadIdx.x] > shared_keys[threadIdx.x + s]) {
            float tmp_key = shared_keys[threadIdx.x];
            shared_keys[threadIdx.x] = shared_keys[threadIdx.x + s];
            shared_keys[threadIdx.x + s] = tmp_key;
            float tmp_val = shared_values[threadIdx.x];
            shared_values[threadIdx.x] = shared_values[threadIdx.x + s];
            shared_values[threadIdx.x + s] = tmp_val;
        }
    }

    __syncthreads(); // Removed the sync to introduce WAR race

    d_keys[tid] = shared_keys[threadIdx.x];
    d_values[tid] = shared_values[threadIdx.x];
}
