// task: Find nearest depot for each delivery (float, batched k-NN, shared memory).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   deliveries: float* - input array of deliveries [batch_size, num_deliveries]
//        depots:     float* - input array of depots    [num_depots, 3] (x,y,z)
//        out_indices:int* - output array of indices [batch_size, num_deliveries]
// bounds: batch_size > 0, num_deliveries > 0, num_depots > 0
// launch: blockDim.x * blockDim.y * blockDim.z <= num_deliveries

__device__ float distance3d(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(const float* deliveries, const float* depots,
                                        int* out_indices, int batch_size, int num_deliveries, int num_depots) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_deliveries) return;

    int best_index = -1;
    float min_distance = INFINITY;

    for (int i = 0; i < batch_size; ++i) {
        float x = deliveries[idx + i * num_deliveries];
        float y = deliveries[idx + i * num_deliveries + 1];
        float z = deliveries[idx + i * num_deliveries + 2];

        for (int j = 0; j < num_depots; ++j) {
            float x_d = depots[j * 3];
            float y_d = depots[j * 3 + 1];
            float z_d = depots[j * 3 + 2];

            float dist = distance3d(x, y, z, x_d, y_d, z_d);
            if (dist < min_distance) {
                best_index = j; // Removed __syncthreads() here
                min_distance = dist;
            }
        }
    }

    out_indices[idx] = best_index;
}
