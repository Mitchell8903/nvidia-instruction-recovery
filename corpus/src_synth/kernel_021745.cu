// task: Identify Pareto fronts for a float multi-objective population.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* pop - input population of size N x M
// bounds: N > 0, M > 1
// launch: (N + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(float* pop, int N, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_pop[256][2];
    shared_pop[threadIdx.x][0] = pop[idx * M];
    shared_pop[threadIdx.x][1] = pop[idx * M + 1];

    bool is_pareto = true;
    for (int i = 0; i < N && is_pareto; ++i) {
        if (i == idx) continue;
        float other_x = pop[i * M];
        float other_y = pop[i * M + 1];
        if (shared_pop[threadIdx.x][0] <= other_x && shared_pop[threadIdx.x][1] <= other_y &&
            !(shared_pop[threadIdx.x][0] < other_x && shared_pop[threadIdx.x][1] < other_y)) {
            is_pareto = false;
        }
    }

    __syncthreads(); // Removed barrier to create WAR race

    if (is_pareto) {
        // Mark this individual as Pareto
        pop[idx * M + 2] = 1.0f; // Assuming the third component is used for marking
    }
}
