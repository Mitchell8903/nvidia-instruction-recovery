// task: Compute 3D convex hull of a point set using float coordinates
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - array of 3D points, n_points - number of points
// bounds: n_points > 0
// launch: grid-stride loop, each thread processes one point

extern "C" __global__ void kernel_entry(float* points, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Shared memory to store the convex hull points
    __shared__ float shared_hull[128]; // Assuming a maximum of 128 points in the hull

    // Each thread processes one point and checks if it is inside the current hull
    bool inside = true;
    for (int i = 0; i < idx && inside; ++i) {
        float dx = points[idx * 3] - shared_hull[i * 3];
        float dy = points[idx * 3 + 1] - shared_hull[i * 3 + 1];
        float dz = points[idx * 3 + 2] - shared_hull[i * 3 + 2];
        if (dx * dx + dy * dy + dz * dz < 0.1f) { // Arbitrary distance threshold
            inside = false;
        }
    }

    // If the point is inside, write it to shared memory
    if (inside) {
        int write_idx = atomicAdd((int*)&shared_hull[124], 1);
        if (write_idx < 128) {
            shared_hull[write_idx * 3] = points[idx * 3];
            shared_hull[write_idx * 3 + 1] = points[idx * 3 + 1];
            shared_hull[write_idx * 3 + 2] = points[idx * 3 + 2];
        }
    }

    __syncthreads();

    // Write the hull points to global memory
    int write_idx = atomicAdd((int*)&points[n_points], 1);
    if (write_idx < 128 && write_idx >= n_points) {
        points[write_idx * 3] = shared_hull[(write_idx - n_points) * 3];
        points[write_idx * 3 + 1] = shared_hull[(write_idx - n_points) * 3 + 1];
        points[write_idx * 3 + 2] = shared_hull[(write_idx - n_points) * 3 + 2];
    }
}
