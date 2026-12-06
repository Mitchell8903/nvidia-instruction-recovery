// task: Batched point decompression for 256-bit ECC points, checking validity.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - Pointer to array of compressed ECC points
//         valid  - Output array indicating valid points
// bounds: points is at least (gridDim.x * blockDim.x) * 32 bytes aligned
// launch: gridDim.x * blockDim.x >= number_of_points / 8

__device__ __forceinline__ bool isValidPoint(const char* point) {
    // Implement point validity check here
    // Return true if the point is valid, false otherwise
}

extern "C" __global__ void kernel_entry(const char* points, char* valid) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long pointIndex = static_cast<long long>(idx) * 32;

    if (pointIndex >= sizeof(points)) return;

    char* pointData = const_cast<char*>(points) + pointIndex;
    bool isValid = isValidPoint(pointData);

    // Remove the __syncthreads() here
    valid[idx] = static_cast<char>(isValid);
}
