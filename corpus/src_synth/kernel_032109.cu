// task: Calculate Haversine distance matrix (float, dense output).
// injection_type: safe

#include <cuda_runtime.h>

// args:   lat1, lon1, lat2, lon2 - input latitude and longitude arrays
// bounds: n - number of points in each array, must be positive
// launch: 1D grid with size n

__device__ float haversine(float lat1, float lon1, float lat2, float lon2) {
    const float R = 6371000.0f; // Earth's radius in meters
    float dLat = (lat2 - lat1) * M_PI / 180.0f;
    float dLon = (lon2 - lon1) * M_PI / 180.0f;
    float a = sin(dLat / 2) * sin(dLat / 2) + cos(lat1 * M_PI / 180.0f) * cos(lat2 * M_PI / 180.0f) * sin(dLon / 2) * sin(dLon / 2);
    float c = 2 * atan2(sqrt(a), sqrt(1 - a));
    return R * c;
}

extern "C" __global__ void kernel_entry(float* lat1, float* lon1, float* lat2, float* lon2, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = haversine(lat1[idx], lon1[idx], lat2[idx], lon2[idx]);
    }
}
