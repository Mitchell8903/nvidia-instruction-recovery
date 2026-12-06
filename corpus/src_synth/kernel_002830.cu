// task: Generate uniform samples within a unit square (float2 seed, float2 output_sample).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed - input 2D float vector representing the random seed
//         output_sample - output 2D float vector to store the sample
// bounds: none, but assumes valid floats for seed and pointers for output_sample
// launch: grid-stride loop over single block of one thread

extern "C" __global__ void kernel_entry(float2 seed, float2* output_sample) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        // Ensure the seed values are within [0, 1)
        seed.x = fmod(seed.x, 1.0f);
        seed.y = fmod(seed.y, 1.0f);

        // Generate a uniform sample in the unit square
        output_sample[0].x = seed.x;  // Remove __syncthreads() here
        output_sample[0].y = seed.y;
    }
}
