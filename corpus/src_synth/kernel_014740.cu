// task: Generate uniform float numbers (Threefry4x32-20) generating numbers for multiple output arrays simultaneously.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: 64-bit initial seed for Threefry4x32-20
//         out1: Pointer to first output array of floats
//         out2: Pointer to second output array of floats
//         count: Number of elements to generate in each output array
// bounds: seed is a valid 64-bit integer, out1 and out2 are not NULL, count > 0
// launch: grid size * block size * 32 should be at least count

extern "C" __global__ void kernel_entry(unsigned long long seed, float* out1, float* out2, int count) {
    unsigned long long local_seed = seed + (blockIdx.x * blockDim.x + threadIdx.x);
    __shared__ unsigned long long shared_state[4];
    
    // Initialize shared state
    for (int i = threadIdx.x; i < 4; i += blockDim.x) {
        shared_state[i] = local_seed + i;
    }
    __syncthreads();

    // Grid-stride loop to handle multiple elements
    int stride = gridDim.x * blockDim.x * 32;
    for (int index = blockIdx.x * blockDim.x * 32 + threadIdx.x; index < count; index += stride) {
        unsigned long long state[4] = {shared_state[0], shared_state[1], shared_state[2], shared_state[3]};
        
        // Threefry4x32-20 step
        for (int i = 0; i < 20; ++i) {
            unsigned long long s = state[i % 4];
            unsigned int a = s ^ (s >> 7);
            unsigned int b = s ^ (s << 9);
            s = ((a * b) | 1) + s;
            state[i % 4] = s;
        }

        // Output results
        out1[index] = __uint_as_float(state[0]);
        out2[index] = __uint_as_float(state[1]);

        // Introduce WAW data race by removing the atomic update
        shared_state[0] = state[0];
        shared_state[1] = state[1];
        shared_state[2] = state[2];
        shared_state[3] = state[3];
    }
    __syncthreads();
}
