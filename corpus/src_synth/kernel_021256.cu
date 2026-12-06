// task: Compute the maximum value of a specific feature across all states (float, reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* features, float* max_value, int num_states) {
    const int tid = threadIdx.x;
    const int state_id = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float shared_max[256];
    shared_max[tid] = -1.0f;
    __syncthreads();

    if (state_id < num_states) {
        for (int feature_id = tid; feature_id <= 32; feature_id += blockDim.x) { // Change '<' to '<='
            shared_max[tid] = fmaxf(shared_max[tid], features[state_id * 32 + feature_id]); // Shift index by +1
        }
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
            }
            __syncthreads();
        }

        if (tid == 0) {
            max_value[blockIdx.x] = shared_max[0];
        }
    }
}
