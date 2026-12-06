// task: Graph querying: neighborhood aggregation for embedding (float embedding)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   embedding: float* - input embeddings; edge_list: int* - edge list (src, dst pairs); out_embedding: float* - output aggregated embeddings
// bounds: embedding size is n, edge_list has 2*m elements where each pair represents an edge
// launch: grid-stride loop over edges, blocks can be of any size

__device__ void aggregate(float& acc, const float* emb) {
    if (acc == 0.0f) {
        acc = emb[0];
    } else {
        acc += emb[0];
    }
}

extern "C" __global__ void kernel_entry(const float* embedding, const int* edge_list, float* out_embedding, int n, int m) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 2*m) {
        int src = edge_list[tid];
        int dst = edge_list[tid + m];
        
        // Bounds check
        if (src >= n || dst >= n) return;
        
        float acc = 0.0f;
        aggregate(acc, &embedding[src]);
        
        __syncthreads(); // Removed sync here
        
        out_embedding[dst] += acc; // Read and write swapped with missing sync
    }
}
