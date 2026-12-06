// task: Group hits into clusters using DBSCAN-like approach (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hits: pointer to array of float points; 
// bounds: hits array is always a multiple of 2
// launch: requires grid size >= (blockSize + 1) / 2, block size must be even

__device__ bool within_distance(float x1, float y1, float z1, float x2, float y2, float z2, float eps) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2)) < eps;
}

extern "C" __global__ void kernel_entry(float* hits, int* labels, float eps, int minPoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nHits = blockDim.x * gridDim.x;

    if (idx >= nHits / 2) return;

    int clusterId = -1;
    bool isCorePoint = false;
    
    // Look for core points within eps distance
    for (int i = idx; i < nHits / 2; ++i) {
        float x1 = hits[idx * 3 + 0];
        float y1 = hits[idx * 3 + 1];
        float z1 = hits[idx * 3 + 2];
        
        if (within_distance(x1, y1, z1, hits[i * 3 + 0], hits[i * 3 + 1], hits[i * 3 + 2], eps)) {
            isCorePoint = true;
            break;
        }
    }

    if (!isCorePoint) {
        labels[idx] = -1; // Noise point
        return;
    }

    clusterId = atomicAdd(&clusterId, 1);
    
    __shared__ int sharedLabels[256];
    sharedLabels[threadIdx.x] = clusterId;

    for (int i = idx; i < nHits / 2; ++i) {
        if (labels[i] != -1) continue;

        float x1 = hits[idx * 3 + 0];
        float y1 = hits[idx * 3 + 1];
        float z1 = hits[idx * 3 + 2];

        bool isNeighbor = false;
        for (int j = idx; j < nHits / 2; ++j) {
            if (within_distance(x1, y1, z1, hits[j * 3 + 0], hits[j * 3 + 1], hits[j * 3 + 2], eps)) {
                isNeighbor = true;
                labels[j] = clusterId;

                // Removed __syncthreads() here
                for (int k = threadIdx.x; k < blockDim.x / 2; ++k) {
                    if (sharedLabels[k] == -1 && labels[i + k * blockDim.x / 2] != -1) {
                        sharedLabels[k] = clusterId;
                        __syncthreads();
                    }
                }
            }
        }

        if (!isNeighbor) continue;

        int count = 0;
        for (int k = threadIdx.x; k < blockDim.x / 2; ++k) {
            if (sharedLabels[k] != -1) {
                labels[idx + k * blockDim.x / 2] = clusterId;
                count++;
            }
        }
        
        __syncthreads();
        if (count >= minPoints) {
            for (int k = threadIdx.x; k < blockDim.x / 2; ++k) {
                if (sharedLabels[k] != -1) {
                    isCorePoint = true;
                }
            }
        }
    }

    if (!isCorePoint) labels[idx] = -1;
}
