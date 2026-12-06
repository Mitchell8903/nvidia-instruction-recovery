// task: Update float pheromone trails with MMAS specific min/max limits
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pheromone_trails [float*]: Pointer to the pheromone trails array.
//         min_value     [float]: The minimum allowable value for pheromone trails.
//         max_value     [float]: The maximum allowable value for pheromone trails.
// bounds: pos_x, pos_y are within the bounds of the pheromone_trails array.
// launch: 1 block per row, 1 thread per element in the row.

__device__ float clamp(float value, float min_value, float max_value) {
    return fminf(fmaxf(value, min_value), max_value);
}

extern "C" __global__ void kernel_entry(
    float* pheromone_trails,
    float min_value,
    float max_value,
    int width,
    int height
) {
    const int pos_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos_y = blockIdx.y;

    if (pos_x < width && pos_y < height) {
        const long long index = static_cast<long long>(pos_y) * width + pos_x;
        float& pheromone = pheromone_trails[index];
        __syncthreads();  // Remove this barrier
        pheromone = clamp(pheromone, min_value, max_value);
    }
}
