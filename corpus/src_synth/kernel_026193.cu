// task: Update live points in Nested Sampling (float, new samples with higher likelihood)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data_ptr (input float*), new_samples_ptr (input float*), likelihoods_ptr (input float*), live_indices_ptr (output int*), N (int)
// bounds: 0 <= i < N, 0 <= live_indices[i] < N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data_ptr, float* new_samples_ptr, float* likelihoods_ptr, int* live_indices_ptr, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float current_likelihood = likelihoods_ptr[live_indices_ptr[idx]];
        __syncthreads(); // Added synchronization barrier
        float new_likelihood = likelihoods_ptr[idx];
        
        if (new_likelihood > current_likelihood) {
            live_indices_ptr[idx] = idx;
        }
    }
}
