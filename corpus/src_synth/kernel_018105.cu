// task: Compute L1 distance for float descriptors (float32)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* descriptors, float* distances, int num_descriptors) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_descriptors) return;

    const float* desc1 = &descriptors[tid * 3];
    float min_distance = __FLT_MAX__;

    for (int i = 0; i < num_descriptors; ++i) {
        const float* desc2 = &descriptors[i * 3];
        float distance = 0.0f;

        for (int j = 0; j < 3; ++j) {
            float diff = desc1[j] - desc2[j];
            distance += fabs(diff);
        }

        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    distances[tid] = min_distance; // Removed __syncthreads()
}
