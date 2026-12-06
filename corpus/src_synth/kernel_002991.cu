// task: Compute SAH costs for BVH splits (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   left_count - number of objects in the left child
//         right_count - number of objects in the right child
//         left_bounds - bounds of the left child
//         right_bounds - bounds of the right child
//         cost - output variable to store the SAH cost
// bounds: left_count and right_count are non-negative
// launch: grid-stride loop over all possible splits
extern "C" __global__ void kernel_entry(int left_count, int right_count, const float* left_bounds, const float* right_bounds, float* cost) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate the cost for split at index 'idx'
    float left_min = 0.0f;
    float left_max = 0.0f;
    float right_min = 0.0f;
    float right_max = 0.0f;

    for (int i = 0; i < idx + 1; ++i) {
        left_min += left_bounds[i * 3];
        left_max += left_bounds[i * 3 + 2];
    }

    for (int i = idx + 1; i < left_count + right_count; ++i) {
        right_min += right_bounds[(i - idx - 1) * 3];
        right_max += right_bounds[(i - idx - 1) * 3 + 2];
    }

    float split_cost = (idx + 1) * (left_max - left_min) + (left_count + right_count - idx - 1) * (right_max - right_min);
    cost[0] = split_cost; // WAW data race vulnerability
}
