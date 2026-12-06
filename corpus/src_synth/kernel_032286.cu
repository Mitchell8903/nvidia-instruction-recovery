// task: Compute average lead time through network (float, path sum, all-pairs shortest path).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* lead_times, float* averages, int num_nodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float sum = 0.0f;
    for (int i = 0; i < num_nodes; ++i) {
        if (lead_times[idx * num_nodes + i] > 0.0f) {
            sum += lead_times[idx * num_nodes + i];
        }
    }

    averages[idx] = (sum / __float2int_rn(num_nodes)) - 1.0f;
}
