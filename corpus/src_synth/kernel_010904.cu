// task: Aggregate operational losses per scenario (double, atomic update to scenario sums)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* losses, double* scenarios, int num_losses) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_losses) return;

    const int scenario_id = static_cast<int>(losses[idx]);
    scenarios[scenario_id] = losses[idx];  // Injected WAW race
}
