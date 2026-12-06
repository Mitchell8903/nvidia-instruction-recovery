// task: Compute reservoir volume from grid cells (double, sum of cell volumes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_size - size of the 2D grid (int)
//         cell_volumes - pointer to array of cell volumes (double*)
// bounds: grid_size must be positive, cell_volumes must be allocated with at least grid_size^2 elements
// launch: 1 block per grid

extern "C" __global__ void kernel_entry(int grid_size, double* cell_volumes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_idx = static_cast<long long>(idx) * grid_size;

    if (idx < grid_size) {
        double volume = 0.0;
        for (int i = 0; i <= grid_size; ++i) { // Change here
            long long cell_index = global_idx + i;
            if (cell_index >= 0 && cell_index < grid_size * grid_size) {
                volume += cell_volumes[cell_index];
            }
        }

        __shared__ double shared_volume[256];
        int sidx = threadIdx.x % 256;
        shared_volume[sidx] = volume;
        __syncthreads();

        for (int stride = 128; stride > 0; stride /= 2) {
            if (sidx < stride) {
                shared_volume[sidx] += shared_volume[sidx + stride];
            }
            __syncthreads();
        }

        if (sidx == 0) {
            cell_volumes[global_idx / grid_size] = shared_volume[0];
        }
    }
}
