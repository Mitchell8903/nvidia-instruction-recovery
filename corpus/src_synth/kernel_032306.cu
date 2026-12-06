// task: Optimize replenishment routes (int, internal vehicle routing heuristic).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   demand[] - array of demands for each location
// bounds: demand[] is positive and has a known length
// launch: grid size should be at least as large as the number of locations

extern "C" __global__ void kernel_entry(int* demand, int num_locations) {
    const long long loc = blockIdx.x * blockDim.x + threadIdx.x;
    if (loc >= num_locations) return;

    // Example operation: calculate a simple heuristic score
    int score = 0;
    for (long long i = 0; i < num_locations; ++i) {
        if (i != loc && demand[i] > 0) {
            score += abs(loc - i);
        }
    }

    // Store the result in a shared memory array or directly modify demand[]
    demand[loc] = score;  // WAW data race: multiple threads can write to 'demand[loc]' without coordination
}
