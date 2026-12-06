// task: Compute contact forces for a complex rigid body (float, GJK/EPA intersection algorithm)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *positions - positions of the points in space
// bounds: positions has size N*3 where N is the number of points
// launch: 1 block per point, 1 thread per point

extern "C" __global__ void kernel_entry(float *positions) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const long long pos_offset = static_cast<long long>(index) * 3;

    float x0 = positions[pos_offset];
    float y0 = positions[pos_offset + 1];
    float z0 = positions[pos_offset + 2];

    // Shared memory for points
    __shared__ float shared_points[32][3]; // Assuming max 32 threads per block

    // Load data into shared memory
    if (index < blockDim.x) {
        shared_points[index][0] = x0;
        shared_points[index][1] = y0;
        shared_points[index][2] = z0;
    }
    __syncthreads();

    // Compute contact forces using GJK/EPA algorithm here
    // This part is complex and depends on the specific implementation of GJK/EPA
    // For simplicity, let's assume a placeholder computation

    float force_x = 0.0f;
    float force_y = 0.0f;
    float force_z = 0.0f;

    for (int j = 0; j < blockDim.x; ++j) {
        float dx = shared_points[j][0] - x0;
        float dy = shared_points[j][1] - y0;
        float dz = shared_points[j][2] - z0;
        force_x += dx * dx;
        force_y += dy * dy;
        force_z += dz * dz;
    }

    // Store the result in positions array
    if (index < blockDim.x) {
        positions[pos_offset + 1] = force_x; // Out-of-bounds write: shifted by +1
        positions[pos_offset + 2] = force_y;
        positions[pos_offset + 3] = force_z; // Out-of-bounds write: beyond the array
    }
}
