// task: Compute squared L2 distance between query vector (float) and database vectors (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   q: query vector pointer, db: database vectors pointer, result: output pointer, nq: number of queries, ndim: dimensionality of vectors
// bounds: nq > 0, ndim > 0
// launch: gridDim.x * blockDim.x >= nq

extern "C" __global__ void kernel_entry(const float* q, const float* db, float* result, int nq, int ndim) {
    long long query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= nq) return;

    const float* q_ptr = q + query_idx * ndim;
    float distance_squared = 0.0f;

    for (int i = 0; i < ndim; ++i) {
        float diff = q_ptr[i] - db[i];
        distance_squared += diff * diff;
    }

    // Vulnerability injected: non-atomic write
    result[query_idx] = distance_squared; // WAW data race here
}
