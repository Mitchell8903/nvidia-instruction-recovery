// task: Evaluate float fitness for whale positions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - global memory array of whale positions (float)
// bounds: 0 <= idx < num_whales, 0 <= dim < dim_size
// launch: grid-stride loop over whales and dimensions

extern "C" __global__ void kernel_entry(float* pos) {
    const int num_whales = gridDim.x * blockDim.x;
    const int dim_size = blockDim.y;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long dim = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < num_whales && dim < dim_size) {
        // Example fitness function: sum of squares of position components
        float fitness = 0.0f;
        for (int i = 0; i < dim; ++i) {
            const long long pos_idx = idx * dim + i;
            fitness += pos[pos_idx] * pos[pos_idx];
        }

        // Store the fitness value at the same position
        pos[idx * dim + dim] = fitness; // WAW race introduced here
    }
}
