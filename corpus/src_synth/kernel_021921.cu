// task: Perform a batched evaluation of multi-objective float fitness.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_fitnesses: output array to store fitness evaluations
//         d_objects: input array containing objects for evaluation
//         num_objects: number of objects in the batch
// bounds: num_objects > 0
// launch: grid size must be at least (num_objects + 255) / 256
extern "C" __global__ void kernel_entry(float* d_fitnesses, const float* d_objects, int num_objects) {
    const int obj_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (obj_idx >= num_objects) return;

    // Example fitness evaluation: sum of squares
    float fitness = 0.0f;
    for (int i = 0; i < 4; ++i) { // Assuming each object has 4 features
        float feature = d_objects[obj_idx * 4 + i];
        fitness += feature * feature;
    }

    __syncthreads(); // Remove this barrier to introduce a RAW race

    d_fitnesses[obj_idx] = fitness;
}
