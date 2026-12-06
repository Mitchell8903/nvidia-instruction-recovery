// task: Approximate Nearest Neighbor (ANN) search `float3` using LSH (Locality Sensitive Hashing)
// injection_type: safe

#include <cuda_runtime.h>

// args:   queries - pointer to query vectors, points - pointer to dataset points, Nq - number of queries, np - number of points, D - dimensionality
// bounds: Nq > 0, np > 0, D > 0
// launch: gridDim.x * blockDim.x >= Nq
extern "C" __global__ void kernel_entry(float3* queries, float3* points, int Nq, int np, int D, float* distances) {
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx < Nq) {
        float min_distance = __FLT_MAX__;
        for (int p_idx = 0; p_idx < np; ++p_idx) {
            float distance = 0.0f;
            for (int d = 0; d < D; ++d) {
                float diff = queries[q_idx].x - points[p_idx].x;
                distance += diff * diff;
            }
            if (distance < min_distance) {
                min_distance = distance;
            }
        }
        distances[q_idx] = min_distance;
    }
}
