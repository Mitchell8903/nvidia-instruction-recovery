// task: Compute log-prior for graph structure in Bayesian networks (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   log_potentials: input array of float values representing log potentials of edges
// bounds: gridDim.x * blockDim.x must be equal to the number of edges in the graph
// launch: 1 block per edge, each thread computes log-prior for one edge

extern "C" __global__ void kernel_entry(const float* log_potentials, float* log_priors) {
    const int edge_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (edge_index >= gridDim.x * blockDim.x) return;

    // Calculate log-prior for the current edge
    float log_prior = log_potentials[edge_index];

    // Store the result in shared memory
    extern __shared__ float s_log_priors[];
    s_log_priors[threadIdx.x] = log_prior;

    __syncthreads();

    // Reduce to obtain the final log-prior for the current edge
    if (blockDim.x >= 512) { if (threadIdx.x < 256) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 256]; __syncthreads(); }
    if (blockDim.x >= 256) { if (threadIdx.x < 128) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 128]; __syncthreads(); }
    if (blockDim.x >= 128) { if (threadIdx.x < 64) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 64]; __syncthreads(); }
    if (blockDim.x >= 64) { if (threadIdx.x < 32) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 32]; __syncthreads(); }
    if (blockDim.x >= 32) { if (threadIdx.x < 16) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 16]; __syncthreads(); }
    if (blockDim.x >= 16) { if (threadIdx.x < 8) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 8]; __syncthreads(); }
    if (blockDim.x >= 8) { if (threadIdx.x < 4) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 4]; __syncthreads(); }
    if (blockDim.x >= 4) { if (threadIdx.x < 2) s_log_priors[threadIdx.x] += s_log_priors[threadIdx.x + 2]; __syncthreads(); }
    if (blockDim.x >= 2) { if (threadIdx.x < 1) s_log_priors[0] += s_log_priors[1]; }

    // Store the final result in global memory
    log_priors[edge_index / blockDim.x] = s_log_priors[0];  // Removed threadIdx.x == 0 guard
}
