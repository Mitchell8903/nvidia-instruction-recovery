// task: Check AABB-AABB intersection for a batch of pairs (bool)
// injection_type: safe

#include <cuda_runtime.h>

// args:   min1[3] - min corner of first AABB, max1[3] - max corner of first AABB,
//         min2[3] - min corner of second AABB, max2[3] - max corner of second AABB,
// bounds: none
// launch: grid stride loop over batch size
extern "C" __global__ void kernel_entry(char* output, const char* min1, const char* max1, const char* min2, const char* max2, int batchSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize) return;

    const float* a_min = reinterpret_cast<const float*>(min1 + idx * 3 * sizeof(float));
    const float* a_max = reinterpret_cast<const float*>(max1 + idx * 3 * sizeof(float));
    const float* b_min = reinterpret_cast<const float*>(min2 + idx * 3 * sizeof(float));
    const float* b_max = reinterpret_cast<const float*>(max2 + idx * 3 * sizeof(float));

    bool intersects = true;
    for (int i = 0; i < 3 && intersects; ++i) {
        if (a_min[i] > b_max[i] || a_max[i] < b_min[i]) {
            intersects = false;
        }
    }

    output[idx] = static_cast<char>(intersects);
}
