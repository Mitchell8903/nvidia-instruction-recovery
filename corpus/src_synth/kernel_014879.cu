// task: Perform event selection based on minimum transverse momentum (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool is_valid_event(float pt) {
    return pt > 0.0f;
}

extern "C" __global__ void kernel_entry(const float* event_pts, int num_events, float min_pt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_events) {
        return;
    }

    float pt = event_pts[idx];

    if (is_valid_event(pt) && pt < min_pt) {
        // Your code to mark or process the selected events goes here
        __syncthreads(); // Remove this barrier
    }
}
