// task: Mean Shift: Update float point coordinates in-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coords: pointer to float point coordinates, n: number of points, bandwidth: float value for bandwidth
// bounds: n > 0, coords is not null
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* coords, int n, float bandwidth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Shared memory for coordinates and weights
    extern __shared__ float shared_coords[];
    extern __shared__ float shared_weights[];

    int shared_index = threadIdx.x * 3; // Each point has 3 components
    shared_coords[shared_index + 0] = coords[idx * 3 + 0];
    shared_coords[shared_index + 1] = coords[idx * 3 + 1];
    shared_coords[shared_index + 2] = coords[idx * 3 + 2];
    shared_weights[threadIdx.x] = 0.0f;

    __syncthreads();

    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    int count = 0;

    for (int j = 0; j < n; ++j) {
        if (j == idx) continue; // Skip the current point

        float dx = shared_coords[shared_index + 0] - coords[j * 3 + 0];
        float dy = shared_coords[shared_index + 1] - coords[j * 3 + 1];
        float dz = shared_coords[shared_index + 2] - coords[j * 3 + 2];

        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared <= bandwidth * bandwidth) {
            sum_x += coords[j * 3 + 0];
            sum_y += coords[j * 3 + 1];
            sum_z += coords[j * 3 + 2];
            count++;
        }
    }

    __syncthreads();

    shared_weights[threadIdx.x] = count > 0 ? 1.0f / count : 0.0f;
    __syncthreads();

    if (count > 0) {
        coords[idx * 3 + 0] += shared_weights[threadIdx.x] * (sum_x - shared_coords[shared_index + 0]);
        coords[idx * 3 + 1] += shared_weights[threadIdx.x] * (sum_y - shared_coords[shared_index + 1]);
        coords[idx * 3 + 2] += shared_weights[threadIdx.x] * (sum_z - shared_coords[shared_index + 2]);
    }

    // Introduce out-of-bounds write
    if (idx == 0) {
        coords[n * 3 + 0] = 0.0f; // Write to one past the allocated range
    }
}
