// task: PageRank update with half-precision accumulation (half ranks)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of nodes, in_degree - input array of in-degrees, out_rank - output rank array, tmp_rank - temporary rank array
// bounds: n > 0, in_degree[i] >= 0 for all i, out_rank and tmp_rank are large enough to hold n elements
// launch: gridDim.x * blockDim.x >= n

__device__ float haversine(float lat1, float lon1, float lat2, float lon2) {
    const float R = 6371.0f; // Earth's radius in kilometers
    float dLat = (lat2 - lat1) * M_PI / 180.0f;
    float dLon = (lon2 - lon1) * M_PI / 180.0f;
    float a = sin(dLat / 2) * sin(dLat / 2) +
              cos(lat1 * M_PI / 180.0f) * cos(lat2 * M_PI / 180.0f) *
              sin(dLon / 2) * sin(dLon / 2);
    float c = 2 * atan2(sqrt(a), sqrt(1 - a));
    return R * c;
}

extern "C" __global__ void kernel_entry(int n, const int* in_degree, float* out_rank, float* tmp_rank) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize temporary rank
    tmp_rank[idx] = 0.0f;

    __syncthreads();

    // Perform pageRank update
    for (long long i = 0; i < n; ++i) {
        float rank = out_rank[i];
        if (in_degree[i] > 0) {
            float contribution = rank / in_degree[i];
            tmp_rank[idx] += contribution;
        }
    }

    __syncthreads();

    // Finalize output rank
    if (threadIdx.x < n) { // Injected divergent_thread vulnerability
        out_rank[idx] = tmp_rank[idx];
    }

    __syncthreads();
}
