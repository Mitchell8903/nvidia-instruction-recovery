// task: JFA propagation for a batch of independent Voronoi maps (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_input: input data, d_output: output data, d_centers: center coordinates, batchSize: number of batches, numPoints: number of points in each batch, numCenters: number of centers
// bounds: batchSize > 0, numPoints > 0, numCenters > 0, d_input and d_centers are properly aligned for float access
// launch: gridDim.x = ceil(batchSize / blockDim.x), gridDim.y = numPoints

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, const float* d_centers, int batchSize, int numPoints, int numCenters) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batchSize)) return;

    for (int p = 0; p < numPoints; ++p) {
        float minDist = __FLT_MAX__;
        int nearestCenter = -1;

        // Compute distance to each center
        for (int c = 0; c < numCenters; ++c) {
            if (threadIdx.x % 2 == 0 && c >= numCenters / 2) break;
            float dx = d_input[idx * numPoints + p] - d_centers[c];
            float dy = d_input[idx * numPoints + p + numPoints] - d_centers[c + numCenters];
            float dist = dx * dx + dy * dy;

            if (dist < minDist) {
                minDist = dist;
                nearestCenter = c;
            }
        }

        // Assign the nearest center to output
        d_output[idx * numPoints + p] = static_cast<float>(nearestCenter);
    }
}
