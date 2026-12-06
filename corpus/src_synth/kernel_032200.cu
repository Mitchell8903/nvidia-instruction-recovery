// task: Haversine distance matrix (half, dense output, Tensor Cores for intermediate products).
// injection_type: safe

#include <cuda_runtime.h>

// args:   lat1[] - latitude of first set of points as float (N)
//        lon1[] - longitude of first set of points as float (N)
//        lat2[] - latitude of second set of points as float (M)
//        lon2[] - longitude of second set of points as float (M)
// bounds: N > 0, M > 0
// launch: grid-stride loop with block size (32, 32)

__device__ float haversine(float lat1, float lon1, float lat2, float lon2) {
    const float R = 6371.0f; // Earth radius in km
    float dLat = lat2 - lat1;
    float dLon = lon2 - lon1;
    float a = sin(dLat / 2) * sin(dLat / 2) +
              cos(lat1) * cos(lat2) *
              sin(dLon / 2) * sin(dLon / 2);
    float c = 2 * atan2(sqrt(a), sqrt(1 - a));
    return R * c;
}

extern "C" __global__ void kernel_entry(const float* lat1, const float* lon1,
                                        const float* lat2, const float* lon2,
                                        float* output, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        int row = idx / M;
        int col = idx % M;
        output[idx] = haversine(lat1[row], lon1[row], lat2[col], lon2[col]);
    }
}
