// task: Compute path length for a trajectory with varying segment types (float, mixed-mode).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   traj: trajectory data, seg_types: segment types (0 for float, 1 for mixed-mode), n_segments: number of segments
// bounds: traj must be at least n_segments long, seg_types must match the length of traj
// launch: grid-stride loop over segments

__device__ float calculate_length_float(float a, float b) {
    return abs(a - b);
}

__device__ float calculate_length_mixed(float a, float b, float c) {
    // Assuming mixed-mode means three floats where the third is not used
    return sqrt((a - b) * (a - b) + (b - c) * (b - c));
}

extern "C" __global__ void kernel_entry(float* traj, char* seg_types, int n_segments) {
    long long segment_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (segment_id >= n_segments) return;

    float length = 0.0f;

    if (seg_types[segment_id] == 0) {
        length += calculate_length_float(traj[segment_id * 2], traj[segment_id * 2 + 1]);
    } else if (seg_types[segment_id] == 1) {
        length += calculate_length_mixed(traj[segment_id * 3], traj[segment_id * 3 + 1], traj[segment_id * 3 + 2]);
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Reduction to compute total path length
    if (threadIdx.x == 0) {
        extern __shared__ float shared_lengths[];
        shared_lengths[threadIdx.x] = length;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_lengths[threadIdx.x] += shared_lengths[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            traj[blockIdx.x] = shared_lengths[0];
        }
    }
}
