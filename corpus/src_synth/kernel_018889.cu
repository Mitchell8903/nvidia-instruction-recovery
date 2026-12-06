// task: Generate initial markers for watershed using a `double` precision distance map peaks
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   distMap       - input distance map (float)
//         marker        - output markers (unsigned char)
//         width, height - dimensions of the image
// bounds: distMap is a 2D array with valid values in [0, max_distance]
// launch: blocks_per_grid and threads_per_block must be such that all elements are processed

__device__ __forceinline__ unsigned char assignMarker(double distance) {
    if (distance > 1.0)
        return 1;
    else
        return 255;
}

extern "C" __global__ void kernel_entry(const float* distMap, unsigned char* marker, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * gridDim.x * blockDim.x;

    if (idx < width * height) {
        double distance = static_cast<double>(distMap[idx]);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        marker[idx] = assignMarker(distance);
    }
}
