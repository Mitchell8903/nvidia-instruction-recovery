// task: Schedule next state transition for a specific `int` agent using current state and RNG (per-thread)
// injection_type: safe

// args:   int agentState - current state of the agent; long long seed - initial seed for random number generation
// bounds: agentState is within valid range [0, 3]; seed is a valid positive integer
// launch: one block per thread

extern "C" __global__ void kernel_entry(int* nextStates, int* agentStates, long long* seeds) {
    int tid = threadIdx.x;
    int agentState = agentStates[tid];
    long long seed = seeds[tid];

    // Generate a random number
    unsigned int randNum = __popc(seed);
    seed *= 2862933555777941757ull; // MurmurHash3 finalizer

    // Schedule next state transition based on the random number and current state
    switch (agentState) {
        case 0:
            if (randNum % 2 == 0)
                nextStates[tid] = 1;
            else
                nextStates[tid] = 3;
            break;
        case 1:
            if (randNum % 2 == 0)
                nextStates[tid] = 2;
            else
                nextStates[tid] = 0;
            break;
        case 2:
            if (randNum % 2 == 0)
                nextStates[tid] = 3;
            else
                nextStates[tid] = 1;
            break;
        case 3:
            if (randNum % 2 == 0)
                nextStates[tid] = 0;
            else
                nextStates[tid] = 2;
            break;
    }

    // Store the updated seed back for future use
    seeds[tid] = seed;
}
