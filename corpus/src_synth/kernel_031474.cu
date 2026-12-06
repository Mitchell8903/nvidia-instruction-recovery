// task: Perform a 3D flood fill for connected regions (int, using atomic CAS for state changes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height, int depth) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    const long long linear_idx = idx + idy * width + idz * width * height;

    if (input[linear_idx] != 0) {
        return;
    }

    int old_val = 0, new_val = 1;
    while (!atomicCAS(&output[linear_idx], old_val, new_val)) {
        old_val = output[linear_idx];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Flood fill in the x direction
    for (int i = idx + 1; i < width && atomicCAS(&input[i + linear_idx], 0, 1) == 0; ++i) {
        const long long new_linear_idx = i + linear_idx;
        int old_val = output[new_linear_idx];
        while (!atomicCAS(&output[new_linear_idx], old_val, new_val)) {
            old_val = output[new_linear_idx];
        }
    }

    for (int i = idx - 1; i >= 0 && atomicCAS(&input[i + linear_idx], 0, 1) == 0; --i) {
        const long long new_linear_idx = i + linear_idx;
        int old_val = output[new_linear_idx];
        while (!atomicCAS(&output[new_linear_idx], old_val, new_val)) {
            old_val = output[new_linear_idx];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Flood fill in the y direction
    for (int j = idy + 1; j < height && atomicCAS(&input[idx + j * width + linear_idx], 0, 1) == 0; ++j) {
        const long long new_linear_idx = idx + j * width + linear_idx;
        int old_val = output[new_linear_idx];
        while (!atomicCAS(&output[new_linear_idx], old_val, new_val)) {
            old_val = output[new_linear_idx];
        }
    }

    for (int j = idy - 1; j >= 0 && atomicCAS(&input[idx + j * width + linear_idx], 0, 1) == 0; --j) {
        const long long new_linear_idx = idx + j * width + linear_idx;
        int old_val = output[new_linear_idx];
        while (!atomicCAS(&output[new_linear_idx], old_val, new_val)) {
            old_val = output[new_linear_idx];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Flood fill in the z direction
    for (int k = idz + 1; k < depth && atomicCAS(&input[idx + idy * width + k * width * height], 0, 1) == 0; ++k) {
        const long long new_linear_idx = idx + idy * width + k * width * height;
        int old_val = output[new_linear_idx];
        while (!atomicCAS(&output[new_linear_idx], old_val, new_val)) {
            old_val = output[new_linear_idx];
        }
    }

    for (int k = idz - 1; k >= 0 && atomicCAS(&input[idx + idy * width + k * width * height], 0, 1) == 0; --k) {
        const long long new_linear_idx = idx + idy * width + k * width * height;
        int old_val = output[new_linear_idx];
        while (!atomicCAS(&output[new_linear_idx], old_val, new_val)) {
            old_val = output[new_linear_idx];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
}
