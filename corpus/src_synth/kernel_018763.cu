// task: K-Means centroid initialization reading random seeds from `__constant__` memory (single block)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seeds (input, constant), centroids (output), n_points (input, int), k (input, int)
// bounds: seeds must be at least n_points * k bytes large, centroids must be at least k * dim bytes large
// launch: one block, grid size depends on number of centroids
extern "C" __global__ void kernel_entry(const char* seeds, float* centroids, int n_points, int k) {
    const int tid = threadIdx.x;
    const int cid = blockIdx.x;

    if (cid < k) {
        long long seed_index = static_cast<long long>(tid) * n_points + cid;
        seed_index %= n_points; // Ensure within bounds

        float sum[2] = {0.0f, 0.0f};
        for (int i = 0; i < n_points; ++i) {
            const float* point = reinterpret_cast<const float*>(&seeds[seed_index * sizeof(float)]);
            sum[0] += point[0];
            sum[1] += point[1];
            seed_index++;
        }

        centroids[cid] = sum[0] / static_cast<float>(n_points);
    }
}
