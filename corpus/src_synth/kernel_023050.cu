// task: Compute inertia weight (float) for current iteration (w=w_max - iter * (w_max-w_min)/max_iter).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* w, int iter, float w_max, float w_min, int max_iter) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        const float inertia_weight = w_max - static_cast<float>(iter) * (w_max - w_min) / static_cast<float>(max_iter);
        // Removed __syncthreads()
        atomicExch(w, inertia_weight);
    }
}
