// task: Detect and remove duplicate triangles in an indexed mesh (uint indices)
// injection_type: oob_read

#include <cuda_runtime.h>

#define MAX_TRIANGLES 1024 * 1024

__device__ bool areTrianglesEqual(uint3 a, uint3 b) {
    return (a.x == b.x && a.y == b.y && a.z == b.z);
}

extern "C" __global__ void kernel_entry(
    uint* indices,
    int num_indices,
    uint* unique_indices,
    int* num_unique
) {
    extern __shared__ uint3 shared_buffer[];
    uint tid = threadIdx.x;
    uint grid_stride = blockDim.x * gridDim.x;

    if (tid >= MAX_TRIANGLES) return;

    uint3 current_triangle = make_uint3(
        indices[tid * 3 + 0],
        indices[tid * 3 + 1],
        indices[tid * 3 + 2]
    );

    shared_buffer[tid] = current_triangle;
    __syncthreads();

    if (tid == 0) {
        unique_indices[0] = current_triangle.x;
        unique_indices[1] = current_triangle.y;
        unique_indices[2] = current_triangle.z;
        *num_unique = 1;
    }

    __syncthreads();

    for (uint i = 1; i <= grid_stride; ++i) { // Change '<' to '<='
        if (tid + i >= num_indices / 3) break;

        uint3 candidate_triangle = make_uint3(
            indices[(tid + i) * 3 + 0],
            indices[(tid + i) * 3 + 1],
            indices[(tid + i) * 3 + 2]
        );

        bool is_duplicate = false;
        for (uint j = 0; j < *num_unique; ++j) {
            if (areTrianglesEqual(candidate_triangle, shared_buffer[j])) {
                is_duplicate = true;
                break;
            }
        }

        if (!is_duplicate) {
            unique_indices[*num_unique * 3 + 0] = candidate_triangle.x;
            unique_indices[*num_unique * 3 + 1] = candidate_triangle.y;
            unique_indices[*num_unique * 3 + 2] = candidate_triangle.z;
            ++(*num_unique);
        }
    }

    __syncthreads();
}
