// task: Graph metric calculation (e.g., average degree) (float metric)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   nodes: Pointer to node data, degrees: Pointer to degree data, metric_out: Output metric
// bounds: nodes is a valid pointer, degrees is a valid pointer of the same size as nodes, metric_out is a valid pointer
// launch: gridDim.x * blockDim.x equals the number of nodes

extern "C" __global__ void kernel_entry(float* nodes, int* degrees, float* metric_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove bounds check to introduce OOB read
    // if (idx >= nodesSize) return; // Bounds check removed

    float node_value = nodes[idx];
    int degree = degrees[idx];

    // Calculate the metric for this node
    float metric_node = node_value / static_cast<float>(degree);

    __shared__ float shared_metric[256];
    int tid = threadIdx.x;
    shared_metric[tid] = metric_node;
    __syncthreads();

    int s_idx = tid;
    while (s_idx < 256) {
        if (tid + s_idx < 256) {
            shared_metric[tid] += shared_metric[tid + s_idx];
        }
        s_idx *= 2;
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(metric_out, shared_metric[0]);
    }
}
