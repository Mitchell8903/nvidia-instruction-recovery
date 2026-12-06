// task: Generate 192-bit random number for DSA ephemeral key `k` using PCG (warp-level)
// injection_type: war_data_race

// args:   state: pointer to 64-bit initial state, increment: pointer to 64-bit increment
// bounds: none
// launch: one block of warp size

extern "C" __global__ void kernel_entry(long long* state, long long* increment) {
    unsigned int tid = threadIdx.x;
    unsigned int wgid = blockIdx.x * blockDim.x / warpSize;
    unsigned int laneid = tid % warpSize;

    // Initialize local state
    long long local_state = state[wgid];
    long long local_inc = increment[wgid];

    // PCG-XSHR32
    unsigned int result[6];
    for (int i = 0; i < 6; ++i) {
        // Multiply and extract
        long long a = __umulhi(local_state, 5);
        long long b = local_state + a;
        local_state = b;
        long long c = b >> 32;
        result[i] = (unsigned int)c;

        // Update state with increment
        a = __umulhi(local_inc, 6364136223746390353ULL);
        b = local_inc + a;
        local_inc = b;
        c = b >> 32;
        local_inc += c * 0xda9b3d373c6bc909ULL;
    }

    // Store results
    state[wgid] = local_state; // Removed __syncthreads() here
    increment[wgid] = local_inc;

    // Broadcast result to warp members
    for (int i = 1; i < warpSize; ++i) {
        __syncwarp();
        if (laneid + i < warpSize) {
            result[i % 6] += result[laneid];
        }
    }

    // Reduce across warp
    unsigned int final_result[6];
    for (int i = 0; i < 6; ++i) {
        final_result[i] = result[i];
        for (int j = 1; j < warpSize; ++j) {
            __syncwarp();
            if ((laneid & ~(warpSize - 1)) == 0 && laneid + j < warpSize) {
                final_result[i] += final_result[laneid + j];
            }
        }
    }

    // Write out the result
    unsigned int* output = (unsigned int*)state; // Assuming state is large enough to hold the result
    for (int i = 0; i < 6; ++i) {
        output[wgid * 6 + i] = final_result[i];
    }
}
