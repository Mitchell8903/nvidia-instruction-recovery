// task: Batched point decoding for STROBE-style constructions.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points (char*), numPoints (int), stride (int)
// bounds: points is a valid pointer, numPoints > 0, stride > 0
// launch: gridDim.x * blockDim.x >= numPoints

__device__ float decode_point(char* points, int point_index) {
    // Assuming each point occupies 4 bytes (e.g., float coordinates)
    return *(float*)&points[point_index * 4];
}

extern "C" __global__ void kernel_entry(char* points, int numPoints, int stride) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(numPoints)) {
        return;
    }

    float decoded_value = decode_point(points, global_idx);
    // Further processing with decoded_value...

    // Removed __syncthreads() to introduce a race condition
}
