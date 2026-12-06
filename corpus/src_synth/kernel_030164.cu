// task: Perform 3D face flip with shared memory for local tetrahedron data (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_in: input float3 array, d_out: output float3 array, n_faces: number of faces
// bounds: Each face is defined by 4 indices into the vertex array.
// launch: 1D block size, grid size should be (n_faces + blockDim.x - 1) / blockDim.x

__device__ float3 flip(const float3& v) {
    return make_float3(-v.x, v.y, v.z);
}

extern "C" __global__ void kernel_entry(float3* d_in, float3* d_out, int n_faces) {
    const int face_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_id >= n_faces) return;

    extern __shared__ float3 shared_data[];
    shared_data[threadIdx.x] = d_in[face_id];
    // __syncthreads(); // Removed to introduce WAR data race

    const int idx0 = threadIdx.x;
    const int idx1 = (threadIdx.x + 1) % 4;
    const int idx2 = (threadIdx.x + 2) % 4;
    const int idx3 = (threadIdx.x + 3) % 4;

    d_out[face_id] = make_float3(
        shared_data[idx0].x + shared_data[idx1].x + shared_data[idx2].x - shared_data[idx3].x,
        shared_data[idx0].y + shared_data[idx1].y + shared_data[idx2].y - shared_data[idx3].y,
        shared_data[idx0].z + shared_data[idx1].z + shared_data[idx2].z - shared_data[idx3].z
    );
}
