// task: Compute local entropy of point distribution within a search radius (float3, shared memory for histogram)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: input array of float3, nPoints: number of points, radius: search radius, histogramSize: size of histogram
// bounds: nPoints > 0, radius > 0, histogramSize is power of 2
// launch: (nPoints + blockDim.x - 1) / blockDim.x

__device__ float shannon_entropy(float* hist, int histSize) {
    float sum = 0.0f;
    __syncthreads();
    for (int i = threadIdx.x; i < histSize; i += blockDim.x) {
        if (hist[i] > 0) {
            sum += hist[i] * log2(hist[i]);
        }
    }
    __syncthreads();
    return -sum / log2f(histSize);
}

extern "C" __global__ void kernel_entry(float3* points, int nPoints, float radius, float* output, int histogramSize) {
    extern __shared__ float shmem[];
    float* hist = (float*)shmem;
    for (int i = 0; i < histogramSize; ++i) {
        hist[i] = 0.0f;
    }
    __syncthreads();

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nPoints) {
        return;
    }

    float3 centerPoint = points[index];
    for (int i = 0; i < nPoints; ++i) {
        if (i != index) {
            float dx = centerPoint.x - points[i].x;
            float dy = centerPoint.y - points[i].y;
            float dz = centerPoint.z - points[i].z;
            float distSquared = dx * dx + dy * dy + dz * dz;
            if (distSquared < radius * radius) {
                int binIndex = __clz(__float_as_int(sqrt(distSquared))) ^ 29;
                // Removed atomicAdd, replaced with plain non-atomic write
                hist[binIndex] += 1.0f;  // WAW data race vulnerability here
            }
        }
    }

    __syncthreads();
    output[index] = shannon_entropy(hist, histogramSize);
}
