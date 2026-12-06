// task: Raster hydrological sink filling (float, iterative, atomics)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   elevation_map: float* - input elevation data
// bounds: width x height, where width and height are powers of 2
// launch: grid-stride loop with blockDim.x = blockDim.y = 16

extern "C" __global__ void kernel_entry(float* elevation_map, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    __shared__ float shared_buffer[16][16];
    int x_offset = (blockIdx.x % 2) * blockDim.x;
    int y_offset = (blockIdx.y % 2) * blockDim.y;

    shared_buffer[threadIdx.y][threadIdx.x] = elevation_map[idy * width + idx];
    __syncthreads();

    for (int iteration = 0; iteration < 10; ++iteration) {
        if (idx > 0 && idy > 0 && idx < width - 1 && idy < height - 1) {
            float min_neighbor = fminf(
                shared_buffer[threadIdx.y][threadIdx.x - 1],
                fminf(shared_buffer[threadIdx.y][threadIdx.x + 1],
                       fminf(shared_buffer[threadIdx.y - 1][threadIdx.x],
                              shared_buffer[threadIdx.y + 1][threadIdx.x])));

            if (shared_buffer[threadIdx.y][threadIdx.x] > min_neighbor) {
                // Injected WAW race: non-atomic write instead of atomicCAS
                elevation_map[idy * width + idx] = min_neighbor;
            }
        }

        __syncthreads();
    }

    elevation_map[idy * width + idx] = shared_buffer[threadIdx.y][threadIdx.x];
}
