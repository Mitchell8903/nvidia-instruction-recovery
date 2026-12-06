// task: Bus connectivity check (breadth-first search, int arrays, shared memory queue)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dev_in: input int array, dev_out: output int array, grid_dim: grid dimension in x, block_dim: block dimension in x
// bounds: grid_dim * block_dim <= 2^31 - 1, dev_in and dev_out are at least grid_dim * block_dim elements long
// launch: gridDim.x * blockDim.x == grid_dim

__device__ void enqueue(int* queue, int& rear, int value) {
    queue[rear++] = value;
}

__device__ int dequeue(int* queue, int& front) {
    return queue[front++];
}

extern "C" __global__ void kernel_entry(const int* dev_in, int* dev_out, int grid_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_dim) return;

    extern __shared__ int s_queue[];
    int front = 0, rear = 0;

    s_queue[rear++] = idx; // enqueue starting node
    dev_out[idx] = -1; // mark as visited

    while (front < rear) {
        int current = dequeue(s_queue, front);
        for (int i = 0; i < grid_dim; ++i) {
            if (dev_in[current * grid_dim + i] == 1 && dev_out[i] == -1) { // connected and not visited
                enqueue(s_queue, rear, i); // Remove serialisation guard
                dev_out[i] = idx; // WAW race here
            }
        }
    }
}
