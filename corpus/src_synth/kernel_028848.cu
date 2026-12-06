// task: Raster zonal sum calculation (int, atomics, pre-assigned zones)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* output, const int* input, const int* zone_ids, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    int zone_id = zone_ids[idx];

    // Remove __syncthreads()
    atomicAdd(&output[zone_id], input[idx]);
}
