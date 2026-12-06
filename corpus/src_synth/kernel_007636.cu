// task: Filter non-fluid neighbors based on particle type IDs (`int8`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   fluid_ids: pointer to fluid particle type IDs (const int8*),
//        neighbor_ids: pointer to neighbor particle type IDs (const int8*),
//        output_mask: pointer to output mask for filtering non-fluid neighbors (int*),
// bounds: grid size is (nx, ny, nz)
// launch: block size is (16, 16, 16)
extern "C" __global__ void kernel_entry(const int8_t* fluid_ids, const int8_t* neighbor_ids, int* output_mask, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= nx || idy >= ny || idz >= nz) {
        return;
    }

    int linear_idx = idz * (long long)nx * ny + idy * (long long)nx + idx;

    __shared__ int8_t fluid_id;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        fluid_id = fluid_ids[linear_idx];
    }
    __syncthreads();

    // Filter non-fluid neighbors
    if (fluid_id != neighbor_ids[linear_idx]) {
        output_mask[linear_idx] = 1;
    } else {
        output_mask[linear_idx] = 0;
    }

    if (threadIdx.x < 8) { // Introduce barrier divergence
        __syncthreads();
    }
}
