// task: DBSCAN: Initialize all point labels to UNCLASSIFIED
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: Array of points [x, y]
// bounds: None
// launch: 1D grid-stride loop with block size of at least 256

#define UNCLASSIFIED -1

__device__ void initialize_labels(float* points, int* labels, int num_points) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= num_points) { // Introduce out-of-bounds read vulnerability
        labels[index] = UNCLASSIFIED; // Read beyond the array bounds
    }
}

extern "C" __global__ void kernel_entry(float* points, int* labels, int num_points) {
    initialize_labels(points, labels, num_points);
}
