// task: Compute a histogram of 3D Voronoi cell volumes (float, atomic add to histogram).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input points as array of float[3]
//         numPoints: number of points in data
//         histogram: output histogram with bins for cell volumes
// bounds: numPoints > 0, histogram size is predefined and large enough
// launch: gridDim.x * blockDim.x >= numPoints

extern "C" __global__ void kernel_entry(const float* data, int numPoints, float* histogram) {
    __shared__ float sharedHist[256];
    if (threadIdx.x < 256) {
        sharedHist[threadIdx.x] = 0.0f;
    }

    int globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex < numPoints) {
        float point[3];
        point[0] = data[globalIndex * 3];
        point[1] = data[globalIndex * 3 + 1];
        point[2] = data[globalIndex * 3 + 2];

        // Compute Voronoi cell volume (simplified example)
        float volume = point[0] * point[1] * point[2]; // Example operation

        int bin = __float2int_rn(volume / 1.0f); // Example binning
        if (bin >= 0 && bin < 256) {
            atomicAdd(&sharedHist[threadIdx.x], volume);
        }
    }

    // Removed the syncthreads() here to introduce the WAR race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedHist[threadIdx.x] += sharedHist[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&histogram[blockIdx.x], sharedHist[0]);
    }
}
