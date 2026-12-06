// task: Calculate volume of a 3D labeled region (count voxels)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_volume - output buffer to store volume count
// bounds: gridDim.x * blockDim.x, gridDim.y * blockDim.y, gridDim.z * blockDim.z must cover entire region
// launch: 1D or 3D launch with grid size matching region dimensions
extern "C" __global__ void kernel_entry(int* d_volume) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d_volume[0] * d_volume[1] * d_volume[2]) {
        // Perform bounds check inside the grid-stride loop
        const int x = idx % d_volume[0];
        const int y = (idx / d_volume[0]) % d_volume[1];
        const int z = idx / (d_volume[0] * d_volume[1]);
        
        if (x >= 0 && x < d_volume[0] && y >= 0 && y < d_volume[1] && z >= 0 && z < d_volume[2]) {
            // Simulate counting voxels, e.g., count non-zero values
            __ldg(&d_volume[idx]); // Race here due to missing sync
            atomicAdd(d_volume + 3, __ldg(&d_volume[idx]));
        }
    }
}
