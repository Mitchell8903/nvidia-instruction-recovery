// task: DBSCAN: Count `epsilon`-neighbors for double points using texture memory for grid cells
// injection_type: oob_write

#include <cuda_runtime.h>

#define EPSILON 0.1f
#define THRESHOLD 2

__device__ bool isWithinEpsilon(double* points, int idx1, int idx2) {
    double dx = points[idx1 * 2] - points[idx2 * 2];
    double dy = points[idx1 * 2 + 1] - points[idx2 * 2 + 1];
    return dx * dx + dy * dy <= EPSILON * EPSILON;
}

extern "C" __global__ void kernel_entry(double* points, int* labels, int numPoints, int* gridCells) {
    extern __shared__ double sharedGridCells[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    // Initialize shared memory
    for (int i = 0; i < 256; ++i) { // Assuming a maximum of 256 points per block
        sharedGridCells[i] = 0.0;
    }
    __syncthreads();

    int cellId = int(points[idx * 2] / EPSILON);
    if (cellId >= 256 || cellId < 0) return; // Bounds check

    atomicAdd(&sharedGridCells[cellId + 1], 1.0); // Out-of-bounds write
    __syncthreads();

    int neighborCount = 0;
    for (int i = 0; i < numPoints; ++i) {
        if (isWithinEpsilon(points, idx, i)) {
            neighborCount++;
        }
    }

    labels[idx] = neighborCount >= THRESHOLD ? 1 : -1;
}
