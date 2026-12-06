// task: Generate N uniform float inter-arrival times and schedule new events (global memory write)
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of events to generate, seed - random seed for inter-arrival time generation
// bounds: N > 0, seed is valid
// launch: grid size * block size >= N

extern "C" __global__ void kernel_entry(int* events, int N, unsigned int seed) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < N) {
        // Generate a random number using a linear congruential generator
        unsigned int randNum = seed + globalIdx * 123456789;
        for (int i = 0; i < 32; ++i) {
            randNum = randNum * 1664525 + 1013904223;
        }
        float interArrivalTime = static_cast<float>(randNum % 100) / 100.0f; // Uniform in [0, 1)
        events[globalIdx] = static_cast<int>(interArrivalTime * 1000); // Convert to milliseconds
    }
}
