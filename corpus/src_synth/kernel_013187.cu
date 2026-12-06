// task: Resample 3D volume onto a new grid using nearest-neighbor interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   oldVol : input 3D volume to resample
//        oldDims: dimensions of the input volume [x, y, z]
//        newVol : output 3D volume after resampling
//        newDims: dimensions of the output volume [x, y, z]
// bounds: oldVol and newVol are at least the size specified by newDims
// launch: grid stride loop over all voxels in newVol
extern "C" __global__ void kernel_entry(float* oldVol, int3* oldDims, float* newVol, int3* newDims) {
    int3 idx;
    idx.x = blockIdx.x * blockDim.x + threadIdx.x;
    idx.y = blockIdx.y * blockDim.y + threadIdx.y;
    idx.z = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx.x >= newDims->x || idx.y >= newDims->y || idx.z >= newDims->z) return;

    float3 oldIdx;
    oldIdx.x = idx.x * ((float)(oldDims->x - 1) / (newDims->x - 1));
    oldIdx.y = idx.y * ((float)(oldDims->y - 1) / (newDims->y - 1));
    oldIdx.z = idx.z * ((float)(oldDims->z - 1) / (newDims->z - 1));

    int3 oldIdxInt;
    oldIdxInt.x = (int)floor(oldIdx.x);
    oldIdxInt.y = (int)floor(oldIdx.y);
    oldIdxInt.z = (int)floor(oldIdx.z);

    if (oldIdxInt.x < 0 || oldIdxInt.x >= oldDims->x - 1 ||
        oldIdxInt.y < 0 || oldIdxInt.y >= oldDims->y - 1 ||
        oldIdxInt.z < 0 || oldIdxInt.z >= oldDims->z - 1) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    newVol[idx.x + idx.y * newDims->x + idx.z * newDims->x * newDims->y] =
        oldVol[oldIdxInt.x + oldIdxInt.y * oldDims->x + oldIdxInt.z * oldDims->x * oldDims->y];
}
