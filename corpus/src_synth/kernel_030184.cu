// task: Update 3D tetrahedron adjacency after a face flip using shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* adj, int* face_indices, int num_faces) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_faces * 4) return; // Bounds check

    const int face_id = tid / 4;
    const int vertex_index = tid % 4;

    __shared__ char shared_adj[256];
    if (threadIdx.x < 256) {
        shared_adj[threadIdx.x] = adj[tid];
    }
    __syncthreads();

    if (vertex_index == 0) {
        // Flip the face
        int temp = shared_adj[face_id * 4 + 1];
        shared_adj[face_id * 4 + 1] = shared_adj[face_id * 4 + 3];
        shared_adj[face_id * 4 + 3] = temp;
    }

    __syncthreads();

    if (threadIdx.x < num_faces * 4) {
        adj[tid + 1] = shared_adj[threadIdx.x]; // Out-of-bounds write
    }
}
