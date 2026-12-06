// task: Calculate probabilities using texture memory for pheromone and visibility (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromone: double* - pointer to pheromone map
//         visibility: double* - pointer to visibility map
//         output: double* - pointer to output probability map
//         width: int - width of the maps
//         height: int - height of the maps
// bounds: width > 0, height > 0, pheromone and visibility are valid pointers
// launch: at least one block per row, threads per block should be a multiple of width

extern "C" __global__ void kernel_entry(double* pheromone, double* visibility, double* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    long long row_offset = blockIdx.y * width;
    double p = pheromone[row_offset + idx];
    double v = visibility[row_offset + idx];

    if (p < 0 || p > 1 || v < 0 || v > 1) {
        output[row_offset + idx] = 0.0;
        return;
    }

    double probability = p * v;
    output[row_offset + idx] = probability;

    if (threadIdx.x % 2 == 0) __syncthreads();
}
