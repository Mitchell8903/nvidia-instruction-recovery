// task: Update `float` cloud droplet activation threshold.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float update_threshold(float current_threshold, float new_value) {
    return max(current_threshold, new_value);
}

extern "C" __global__ void kernel_entry(
    float *droplet_size, // [in] droplet sizes in micrometers
    float *thresholds,  // [out] updated activation thresholds
    int num_droplets,   // [in] number of droplets
    float min_threshold, // [in] minimum allowable threshold
    float max_threshold  // [in] maximum allowable threshold
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_droplets) {
        return;
    }

    __shared__ float shared_threshold[128];
    int tid = threadIdx.x;
    int s_idx = tid % 128;
    bool in_range = true;

    shared_threshold[s_idx] = thresholds[idx];

    __syncthreads();

    if (s_idx == 0) {
        for (int i = 1; i < 128; ++i) {
            if (shared_threshold[i] < shared_threshold[0]) {
                // WAW race injection: non-atomic write instead of atomicMin
                shared_threshold[0] = shared_threshold[i];
                in_range = false;
            }
        }
    }

    __syncthreads();

    float new_threshold = update_threshold(shared_threshold[0], droplet_size[idx]);

    if (new_threshold < min_threshold) {
        new_threshold = min_threshold;
    } else if (new_threshold > max_threshold) {
        new_threshold = max_threshold;
    }

    thresholds[idx] = new_threshold;
}
