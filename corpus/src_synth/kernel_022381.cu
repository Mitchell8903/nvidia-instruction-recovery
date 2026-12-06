// task: Compute desirability for a single ant-node pair (eta^beta * tau^alpha) (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* eta, const float* tau, float* desirability, int numAnts, int numNodes, float beta, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numAnts * numNodes) {
        int antIdx = idx / numNodes;
        int nodeIdx = idx % numNodes;
        
        desirability[idx] = pow(eta[antIdx * numNodes + nodeIdx], beta) * pow(tau[antIdx * numNodes + nodeIdx], alpha);
    }
}
