// task: Store point cloud data in an Array of Structures format (float3, uchar3, float intensity)
// injection_type: raw_data_race

#include <cuda_runtime.h>

struct PointCloud {
    float3 position;
    uchar3 color;
    float intensity;
};

extern "C" __global__ void kernel_entry(PointCloud *out, const float3 *positions, const uchar3 *colors, const float *intensities, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= count) {
        return;
    }

    out[idx].position = positions[idx]; // Removed __syncthreads()
    out[idx].color = colors[idx];
    out[idx].intensity = intensities[idx];
}
