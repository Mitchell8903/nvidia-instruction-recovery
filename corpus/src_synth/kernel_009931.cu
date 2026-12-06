// task: Compute the spectral similarity score using `double` for `m/z` and `float` for intensity (double, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mz_ref: reference mz values, intens_ref: reference intensity values, size_ref: number of reference points,
//         mz_query: query mz values, intens_query: query intensity values, size_query: number of query points
// bounds: size_ref and size_query are positive integers
// launch: gridDim.x * blockDim.x should be at least max(size_ref, size_query) to avoid bank conflicts

__device__ double distance(double a, double b) {
    return fmin(a, b) / fmax(a, b);
}

extern "C" __global__ void kernel_entry(const double* mz_ref, const float* intens_ref, int size_ref,
                                         const double* mz_query, const float* intens_query, int size_query,
                                         double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size_query) return;

    __shared__ double shared_min_distance[256];
    shared_min_distance[threadIdx.x] = 1.0;
    __syncthreads();

    for (int j = 0; j < size_ref; ++j) {
        double dist = distance(mz_ref[j], mz_query[idx]);
        if (dist < shared_min_distance[threadIdx.x]) shared_min_distance[threadIdx.x] = dist;
    }

    __syncthreads(); // Remove this to introduce a race
    result[idx] = shared_min_distance[0]; // Race here
}
