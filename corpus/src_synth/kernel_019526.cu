// task: Brute-force k-NN search (k=1) for float descriptors (small dataset).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputDescs: float* - descriptor array, descSize: int - size of each descriptor, numDescs: int - number of descriptors, queryDesc: float* - query descriptor, queryId: int - query index, k: int - number of nearest neighbors (k=1)
// bounds: numDescs > 0, descSize > 0
// launch: gridDim.x = 1, blockDim.x = min(numDescs, 256)

__device__ float euclidean_distance(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i <= size; ++i) { // Out-of-bounds read here
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* inputDescs, int descSize, int numDescs, float* queryDesc, int queryId, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numDescs) {
        float dist = euclidean_distance(inputDescs + idx * descSize, queryDesc, descSize);
        // Assuming a shared memory array for the minimum distance and its index is not implemented here.
        // The host code should handle the reduction of distances to find the nearest neighbor.
    }
}
