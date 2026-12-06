// task: Cluster hits into superclusters for electron reconstruction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   hit_x: float array of x coordinates of hits
//         hit_y: float array of y coordinates of hits
//         hit_z: float array of z coordinates of hits
//         supercluster_size: max size of a supercluster
// bounds: all arrays have the same length, at least 1 element
// launch: grid-stride loop over hits

__device__ bool within_radius(float x1, float y1, float z1, float x2, float y2, float z2, float radius) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz <= radius * radius;
}

extern "C" __global__ void kernel_entry(float* hit_x, float* hit_y, float* hit_z, int* supercluster_ids, int supercluster_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int current_id = -1;
    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (within_radius(hit_x[idx], hit_y[idx], hit_z[idx], hit_x[i], hit_y[i], hit_z[i], supercluster_size)) {
            current_id = i % supercluster_size;
            break;
        }
    }

    if (threadIdx.x < 10) { // Introduce divergent_thread vulnerability
        __syncthreads();
    }

    supercluster_ids[idx] = current_id;
}
