// task: CEM compute quality factor (Q) of a cavity (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Q [output], n_samples [input], samples [input]
// bounds: n_samples > 0, samples is properly aligned and allocated
// launch: grid-stride loop with dynamic shared memory for intermediate results

__device__ float compute_contribution(float sample) {
    // Example contribution function (replace with actual)
    return sample * sample;
}

extern "C" __global__ void kernel_entry(float* Q, int n_samples, const float* samples) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(n_samples)) {
        return;
    }

    // Shared memory for intermediate results
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float contribution = compute_contribution(samples[i]);
    shared_data[tid] = contribution;
    
    if (tid < 128) { // Divergent barrier
        __syncthreads();
    }

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        Q[blockIdx.x] = shared_data[0];
    }
}
