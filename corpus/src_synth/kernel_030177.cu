// task: Use warp-level vote to determine active faces for flipping from a local batch (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_faces: float* - Input array of face values
//         dst_faces: float* - Output array of flipped face values
//         num_faces: int    - Number of faces to process
// bounds: num_faces > 0
// launch: (num_faces + 255) / 256, 1, 1

__device__ __forceinline__ bool is_active(float val) {
    return val > 0.5f;
}

extern "C" __global__ void kernel_entry(const float* src_faces, float* dst_faces, int num_faces) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_faces) {
        return;
    }

    float face_val = src_faces[idx];
    bool active = is_active(face_val);

    // Warp-level vote to determine if this face is active
    int warp_id = threadIdx.x / 32;
    int ballot = __ballot_sync(0xFFFFFFFF, active);

    if (threadIdx.x % 32 == 0) {
        dst_faces[idx] = ballot > 0 ? -face_val : face_val;
    }

    // Introduce barrier divergence
    if (threadIdx.x < num_faces / 2) {
        __syncthreads();
    }
}
