// task: Compute average edge length for each face (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* edge_lengths, float* face_averages, int* face_indices, int num_faces) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_faces) return;

    float sum = 0.0f;
    for (int i = face_indices[tid]; i < face_indices[tid + 1]; ++i) {
        sum += edge_lengths[i];
    }

    __shared__ float shared_sum[256];
    int smem_index = threadIdx.x % 256;
    shared_sum[smem_index] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (smem_index < s) {
            shared_sum[smem_index] += shared_sum[smem_index + s];
        }
        __syncthreads();
    }

    if (tid % 256 == 0) {
        face_averages[tid / 256] = shared_sum[0] / (face_indices[tid + 1] - face_indices[tid]);
    }
}
