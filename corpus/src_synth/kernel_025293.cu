// task: General: Batch update centroid sums using `atomicAdd_block` for cooperative groups (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   centroids: pointer to centroids array, data: pointer to data array, weights: pointer to weights array
// bounds: centroids and data arrays have at least gridDim.x * blockDim.x elements each; weights array has the same number of elements as data array
// launch: gridDim.x = number of clusters; blockDim.x = number of samples per cluster

extern "C" __global__ void kernel_entry(float* centroids, float* data, float* weights) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < blockDim.x * gridDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            if (idx + i >= blockDim.x * gridDim.x) break;
            int data_idx = idx + i;
            sum += weights[data_idx] * data[data_idx];  // WAW race introduced here
        }
        
        __shared__ float shared_sum[256];
        int tid = threadIdx.x;
        int sidx = tid % 32;
        int bid = tid / 32;
        
        shared_sum[sidx] = sum;
        __syncthreads();
        
        for (int offset = 16; offset > 0; offset /= 2) {
            if (sidx < offset) {
                shared_sum[sidx] += shared_sum[sidx + offset];
            }
            __syncthreads();
        }
        
        if (sidx == 0) {
            atomicAdd(&centroids[blockIdx.x], shared_sum[bid]);
        }
    }
}
