// task: Cost aggregation with adaptive weights from confidence map (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cost_map: input cost map of size width x height, float
//        conf_map: input confidence map of size width x height, float
//        output:   output aggregated cost map of size width x height, float
// bounds: width and height are positive integers
// launch: grid-stride loop over the entire image

__device__ float calculate_weight(float conf) {
    return conf * conf; // Example weight function based on confidence
}

extern "C" __global__ void kernel_entry(float* cost_map, float* conf_map, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        float weight = calculate_weight(conf_map[idx]);
        output[idx + 1] = cost_map[idx] * weight; // Aggregate cost with weight and out-of-bounds write
    }
}
