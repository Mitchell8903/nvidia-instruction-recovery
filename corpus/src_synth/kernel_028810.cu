// task: Raster hydrological flow accumulation (int, iterative, atomics)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   flow_in [input elevation data], outflow [output flow accumulation], dx [grid spacing in x-direction], dy [grid spacing in y-direction]
// bounds: flow_in is a 2D array with dimensions width x height, outflow is a 2D array of the same dimensions
// launch: gridDim.x * blockDim.x should be at least width and gridDim.y * blockDim.y should be at least height

__device__ void computeFlow(int* flow_in, int* outflow, int width, int height, float dx, float dy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int current_elevation = flow_in[y * width + x];
    outflow[y * width + x] = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue;

            int neighbor_elevation = flow_in[ny * width + nx];
            if (neighbor_elevation < current_elevation) {
                float distance = sqrtf(i * dx * i * dx + j * dy * j * dy);
                outflow[y * width + x] += abs(neighbor_elevation - current_elevation) / distance;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* flow_in, int* outflow, int width, int height, float dx, float dy) {
    if (threadIdx.x < blockDim.x) {
        computeFlow(flow_in, outflow, width, height, dx, dy);
    }
}
