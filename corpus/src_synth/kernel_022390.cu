// task: Calculate probabilities for one ant using shared memory for candidate edges (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ants: pointer to ant data, num_cand_edges: number of candidate edges, ant_id: ID of the current ant
// bounds: ants[num_ants], cand_edges[num_cand_edges]
// launch: 1 block with 1 thread

__device__ double calculate_probability(double edge_score) {
    return exp(edge_score); // Simplified probability calculation for demonstration
}

extern "C" __global__ void kernel_entry(char* ants, short* cand_edges, int num_cand_edges, int ant_id) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < num_cand_edges) {
        double edge_score = *reinterpret_cast<double*>(cand_edges[index]);
        __shared__ double shared_probs[1]; // Shared memory for probability storage

        shared_probs[0] = calculate_probability(edge_score);
        
        // Introduce barrier divergence by moving __syncthreads() inside a conditional block
        if (threadIdx.x < 2) { 
            __syncthreads(); 
        } 
        
        if (threadIdx.x == 0) {
            // Store the result back to global memory
            *reinterpret_cast<double*>(ants + ant_id * num_cand_edges + index) = shared_probs[0];
        }
    }
}
