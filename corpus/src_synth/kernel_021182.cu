// task: Perform a batched dot product for multi-head attention in policy (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   q, k, v: input tensors; o: output tensor; n: number of heads; b: batch size; h: head dimension
// bounds: q[k], k[v], v[o] are 3D tensors of shape (b, n, h); o is a 2D tensor of shape (n, b*h)
// launch: 1D grid with size equal to the number of elements in the output tensor

extern "C" __global__ void kernel_entry(float* q, float* k, float* v, float* o, int n, int b, int h) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int head_index = index / (b * h);
    int batch_index = (index / h) % b;
    int head_dim_index = index % h;

    if (head_index >= n || batch_index >= b || head_dim_index >= h) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < h; ++i) {
        float q_val = q[(batch_index * n + head_index) * h + i];
        float k_val = k[(batch_index * n + i) * h + head_dim_index];
        sum += q_val * k_val;
    }
    // Remove the synchronization barrier
    o[head_index * b * h + batch_index * h + head_dim_index] = sum; // WAR vulnerability introduced here
}
