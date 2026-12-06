// task: Optimize bin packing using int8 for item dimensions (int8, 3D volume check, shared memory).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   items: pointer to array of item dimensions (int8_t[3]), itemCount: number of items, binSize: max bin size (int8_t)
// bounds: itemCount > 0, binSize > 0
// launch: gridSize * blockSize = itemCount

extern "C" __global__ void kernel_entry(int8_t* items, int itemCount, int8_t binSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= itemCount) return;

    int8_t itemWidth = items[idx * 3];
    int8_t itemHeight = items[idx * 3 + 1];
    int8_t itemDepth = items[idx * 3 + 2];

    __shared__ int8_t sharedBin[64]; // Assuming max bin size <= 64
    if (threadIdx.x < binSize) {
        sharedBin[threadIdx.x] = 0;
    }
    
    bool packed = false;
    for (int i = 0; !packed && i < binSize; ++i) {
        int8_t binWidth = sharedBin[i];
        if (binWidth + itemWidth <= binSize) {
            sharedBin[i] += itemWidth;
            packed = true;
        }
    }

    __syncthreads();

    items[idx * 4 + 3] = packed ? 1 : 0; // Mark item as packed or not
}
