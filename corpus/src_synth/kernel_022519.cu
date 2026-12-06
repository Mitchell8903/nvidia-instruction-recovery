// task: Compute probabilities considering a fixed number of nearest neighbors (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int* labels, float* probs, int num_points, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const int point_idx = idx * k;
    float min_distance = 1e9;
    int min_label = -1;

    for (int i = 0; i <= k; ++i) { // Change '<' to '<='
        float distance = data[point_idx + i]; // No change needed here
        if (distance < min_distance) {
            min_distance = distance;
            min_label = labels[point_idx + i]; // No change needed here
        }
    }

    int label_index = min_label * num_points + idx; // No change needed here
    atomicAdd(&probs[label_index], 1.0f); // No change needed here
}
