// task: Perform a cluster analysis on atomic trajectories (float, DBSCAN-like algorithm)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* trajectories, float epsilon, int min_points, float* labels) {
    const long long trajectory_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (trajectory_id >= gridDim.x * blockDim.x) return;

    int label_index = -1;
    for (long long other_id = 0; other_id < gridDim.x * blockDim.x; ++other_id) {
        float distance = 0.0f;
        for (int i = 0; i < 3; ++i) {
            float diff = trajectories[trajectory_id * 3 + i] - trajectories[other_id * 3 + i];
            distance += diff * diff;
        }
        if (distance <= epsilon * epsilon && other_id != trajectory_id) {
            label_index = labels[other_id];
            break;
        }
    }

    if (label_index == -1) {
        int point_count = 0;
        for (long long other_id = 0; other_id < gridDim.x * blockDim.x; ++other_id) {
            float distance = 0.0f;
            for (int i = 0; i < 3; ++i) {
                float diff = trajectories[trajectory_id * 3 + i] - trajectories[other_id * 3 + i];
                distance += diff * diff;
            }
            if (distance <= epsilon * epsilon && other_id != trajectory_id) {
                point_count++;
            }
        }
        if (point_count >= min_points) {
            label_index = gridDim.x * blockDim.x + threadIdx.x;
        }
    }

    labels[trajectory_id] = label_index;
}
