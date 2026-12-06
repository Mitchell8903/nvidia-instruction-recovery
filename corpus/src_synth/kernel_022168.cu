// task: Select parents by assigning each a random partner from the rest of the population.
// injection_type: waw_data_race

// args:   pop (input float array, N elements), partners (output int array, N elements)
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* pop, int* partners) {
    const int N = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float min_distance = __FLT_MAX__;
        int closest_idx = -1;

        for (int i = 0; i < N; ++i) {
            if (i != idx) {
                // Calculate distance between pop[idx] and pop[i]
                float distance = fabs(pop[idx] - pop[i]);
                if (distance < min_distance) {
                    min_distance = distance;
                    closest_idx = i;  // WAW data race: multiple threads can write to closest_idx
                }
            }
        }

        partners[idx] = closest_idx;
    }
}
