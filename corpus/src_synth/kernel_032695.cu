// task: Epidemic model simulation (int, SIR model, state transitions)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - total population size (int), I0 - initial infected count (int), R0 - initial recovered count (int)
// bounds: 0 <= I0 <= N, 0 <= R0 <= N, N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float compute_beta(int S, int I, float beta) {
    return beta * static_cast<float>(I) / S;
}

extern "C" __global__ void kernel_entry(int* states, int N, int I0, int R0, float beta, float gamma) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    int S = 0, I = 0, R = 0;
    if (tid < I0) {
        I = 1;
    } else if (tid < I0 + R0) {
        R = 1;
    }

    for (int t = 1; t <= N; ++t) {
        int newS, newI, newR;
        if (states[tid] == 0) { // Susceptible
            newS = S - compute_beta(S, I, beta);
            newI = I + compute_beta(S, I, beta) - gamma * I;
            newR = R + gamma * I;
        } else if (states[tid] == 1) { // Infected
            newS = S - compute_beta(S, I, beta);
            newI = I + compute_beta(S, I, beta) - gamma * I;
            newR = R + gamma * I;
        } else { // Recovered
            newS = S - compute_beta(S, I, beta);
            newI = I + compute_beta(S, I, beta) - gamma * I;
            newR = R + gamma * I;
        }

        states[tid] = newS + newI + newR; // Removed __syncthreads()

        __syncthreads();
    }
}
