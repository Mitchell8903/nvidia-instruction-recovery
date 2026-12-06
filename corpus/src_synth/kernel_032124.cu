// task: Haversine distance matrix (double, dense output, L2 cache hints).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   lat1: latitude of point 1 in degrees
// bounds: lat1 is a pointer to an array of doubles, lon1 and lat2 are similarly defined
// launch: at least 1 block with at least as many threads as the number of elements in the matrix

__device__ double haversine(double lat1, double lon1, double lat2, double lon2) {
    const double R = 6371.0; // Earth's radius in kilometers
    double dLat = (lat2 - lat1) * M_PI / 180;
    double dLon = (lon2 - lon1) * M_PI / 180;
    double a = sin(dLat / 2) * sin(dLat / 2) +
               cos(lat1 * M_PI / 180) * cos(lat2 * M_PI / 180) *
               sin(dLon / 2) * sin(dLon / 2);
    double c = 2 * atan2(sqrt(a), sqrt(1 - a));
    return R * c;
}

extern "C" __global__ void kernel_entry(double* lat1, double* lon1, double* lat2, double* lon2, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= (long long)(*result)) return;

    int row = idx / (int)(*lat1);
    int col = idx % (int)(*lon1);

    // Inject WAW data race by removing the atomic check
    result[idx] = haversine(lat1[row], lon1[row], lat2[col], lon2[col]);
}
