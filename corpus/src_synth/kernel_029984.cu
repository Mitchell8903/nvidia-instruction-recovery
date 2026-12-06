// task: Insert multiple points concurrently into a Delaunay triangulation using a global queue (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q_in: input queue of points, q_out: output queue of indices, num_points: number of points to insert
// bounds: q_in is valid for indices [0, num_points), q_out is large enough to hold all indices
// launch: grid-stride loop, each thread inserts one point

__device__ void update_queue(float* q_in, float* q_out, int index) {
    // Ensure the point is not already in the queue
    for (int i = 0; i <= index; ++i) {  // Out-of-bounds read: change '<' to '<='
        if (q_out[i] == q_in[index]) return;
    }
    q_out[index] = q_in[index];
}

extern "C" __global__ void kernel_entry(float* q_in, float* q_out, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        update_queue(q_in, q_out, idx);
    }
}
