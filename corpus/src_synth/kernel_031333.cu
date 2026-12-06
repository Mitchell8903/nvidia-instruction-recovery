// task: Extract fluid components from grid cell (float, sum reduction per well)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_data: pointer to float data in 3D grid
//         output:    pointer to float output array for each well
// bounds: grid_data is a 3D array with dimensions (nx, ny, nz)
// launch: kernel must be launched with at least one block per well, with threads equal to the number of cells in the well

extern "C" __global__ void kernel_entry(float* grid_data, float* output) {
    int well_id = blockIdx.x;
    int nx = gridDim.y * blockDim.y; // Assuming x dimension is larger and distributed across blocks
    int ny = blockDim.y;
    int nz = blockDim.z;

    // Bounds check for the well's bounding box
    if (well_id >= gridDim.x) return;

    int start_x = blockIdx.y * blockDim.y + threadIdx.y;
    int start_y = blockIdx.z * blockDim.z + threadIdx.z;
    float sum = 0.0f;

    // Grid stride loop to sum fluid components within the well's bounding box
    for (int i = start_x; i < nx; i += blockDim.y) {
        for (int j = start_y; j < ny; j += blockDim.z) {
            for (int k = 0; k < nz; ++k) {
                int index = ((long long)i * nx + j) * nz + k;
                sum += grid_data[index];
            }
        }
    }

    // Write the result to shared memory and synchronize
    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    s_sum[tid] = sum; // Plain non-atomic write instead of atomicAdd
    __syncthreads();

    // Sum across threads in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }

    // Write the result to global memory from thread 0 of each block
    if (tid == 0) {
        output[well_id] = s_sum[0]; // Plain non-atomic write instead of atomicExch or atomicCAS
    }
}
