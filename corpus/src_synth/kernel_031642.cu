// task: Dynamic economic dispatch (generation cost minimization over time, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pGenCosts[0:Ngen]: generation costs per unit of power output [$/MWh]
//        pDemand: demand for electricity over time [MW]
//        pOutput: array to store the optimal power output for each generator at each time step [MW]
// bounds: Ngen > 0, len(pDemand) > 0
// launch: grid stride loop

__device__ double minCost(double cost1, double cost2) {
    return cost1 < cost2 ? cost1 : cost2;
}

extern "C" __global__ void kernel_entry(
    const double* pGenCosts,
    const double* pDemand,
    double* pOutput,
    int Ngen,
    int Ntime
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Ntime) return;

    for (int gen = 0; gen < Ngen; ++gen) {
        // Missing __syncthreads() here causes WAR race
        double cost = pGenCosts[gen] * min(pDemand[idx], pOutput[gen]);
        pOutput[gen*Ntime + idx] = cost;
    }
}
