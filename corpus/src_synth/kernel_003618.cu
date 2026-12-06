// task: Boruvka's MST iteration on CSR graph (float weights)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data:     pointer to device array of float edge weights
//         rowPtr:   pointer to device array of long long row pointers in CSR format
//         colInd:   pointer to device array of int column indices in CSR format
//         parent:   pointer to device array of int vertex parents, output by the kernel
// bounds: |data| == |rowPtr| - 1 && |colInd| == sum(|rowPtr|_i + 1 for all i)
// launch: (N+255)/256, 256 threads/block

extern "C" __global__ void kernel_entry(
    const float* data,
    const long long* rowPtr,
    const int* colInd,
    int* parent
) {
    extern __shared__ float sharedData[];

    long long v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= gridDim.x) return;

    int u = 0, w = -1;
    float minDist = __FLT_MAX__;
    for (long long j = rowPtr[v]; j < rowPtr[v+1]; ++j) {
        int neighbor = colInd[j];
        if (parent[v] != parent[neighbor]) {
            float dist = data[j];
            if (dist < minDist) {
                minDist = dist;
                u = v;
                w = neighbor;
            }
        }
    }

    sharedData[threadIdx.x] = minDist;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
            sharedData[threadIdx.x] = fminf(sharedData[threadIdx.x], sharedData[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float minDistShared = sharedData[0];
        int parentU, parentW;
        for (long long j = rowPtr[v]; j < rowPtr[v+1]; ++j) {
            int neighbor = colInd[j];
            if (parent[v] != parent[neighbor]) {
                float dist = data[j];
                if (dist == minDistShared && (parentU == 0 || dist <= minDist)) {
                    parentU = u;
                    parentW = neighbor;
                    minDist = dist;
                }
            }
        }

        if (minDist < __FLT_MAX__) {
            atomicMin(&parent[parentU], parentW);
        }
    }
}
