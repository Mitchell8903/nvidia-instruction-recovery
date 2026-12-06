// task: Mean Shift: Find neighbors within bandwidth `h` for a float point
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of points, h - bandwidth, result - output array to store the mean shift vector
// bounds: data must be on device and accessible from kernel, size is a multiple of blockDim.x, gridDim.x
// launch: 1D grid with number of blocks equal to the number of elements in the dataset

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* data, float h, float* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = data[idx * 3];
    float y = data[idx * 3 + 1];
    float z = data[idx * 3 + 2];

    float sum_x = x, sum_y = y, sum_z = z;
    int count = 1;

    __shared__ float shared_data[256 * 3]; // Shared memory for storing nearby points
    int shared_idx = threadIdx.x * 3;
    shared_data[shared_idx] = x;
    shared_data[shared_idx + 1] = y;
    shared_data[shared_idx + 2] = z;
    __syncthreads();

    for (int i = 0; i < blockDim.x && idx + i < size; ++i) {
        float nx = data[(idx + i) * 3];
        float ny = data[(idx + i) * 3 + 1];
        float nz = data[(idx + i) * 3 + 2];
        if (distance(x, y, z, nx, ny, nz) <= h) {
            // WAW race introduced here
            result[idx * 3] += nx;
            result[idx * 3 + 1] += ny;
            result[idx * 3 + 2] += nz;
            count++;
        }
    }

    // Uncommenting the following line will introduce a data race:
    // __syncthreads();
    // result[idx * 3] /= count - x;
    // result[idx * 3 + 1] /= count - y;
    // result[idx * 3 + 2] /= count - z;
}
