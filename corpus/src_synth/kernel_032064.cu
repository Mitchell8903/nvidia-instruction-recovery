// task: Simulate a scenario with mixed human-driven and autonomous vehicles (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* hvs: host vector positions of human-driven vehicles, float* avs: autonomous vehicle positions, int nhv: number of human-driven vehicles, int nav: number of autonomous vehicles, float dt: time step
// bounds: nhv > 0, nav > 0, dt > 0
// launch: (nhv + nav) x 1 blocks of threads, with nhv and nav threads in each block respectively

extern "C" __global__ void kernel_entry(float* hvs, float* avs, int nhv, int nav, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nhv) {
        // Update human-driven vehicle position
        long long pos_idx = 2 * idx;
        float& x = hvs[pos_idx];
        float& y = hvs[pos_idx + 1];
        x += dt; // Simple movement for demonstration
        y += dt;
    } else if (idx - nhv < nav) {
        // Update autonomous vehicle position
        long long pos_idx = 2 * (idx - nhv);
        float& x = avs[pos_idx];
        float& y = avs[pos_idx + 1];
        x += dt; // Simple movement for demonstration
        y += dt;
    }

    __syncthreads();
}
