// task: Point cloud segmentation using intensity similarity (float, k-NN clustering)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points (input), intensities (input), numPoints (input), K (input), clusters (output)
// bounds: numPoints > 0, K > 0
// launch: grid-stride loop over points
extern "C" __global__ void kernel_entry(const float* points, const float* intensities, int numPoints, int K, int* clusters) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float pointIntensity = intensities[idx];
    float minDist = __FLT_MAX__;
    int closestCluster = -1;

    for (int i = 0; i < numPoints; ++i) {
        if (i == idx) continue;

        float dist = fabsf(pointIntensity - intensities[i]);
        if (dist < minDist) {
            minDist = dist;
            closestCluster = i;
        }
    }

    // Race condition introduced: missing __syncthreads()
    clusters[idx] = closestCluster;  // Read from shared/global memory before it has been written
}
