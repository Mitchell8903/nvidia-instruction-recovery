// task: Motion vector refinement for 4x4 sub-block (SAD, local search)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ref_frame: pointer to reference frame data, type char
//         mv:        pointer to motion vectors, type short
//         sad:       output SAD array, type unsigned short
// bounds: ref_frame is 16x16, mv points to a 4x4 block of motion vectors, sad is 4x4
// launch: (8, 8) grid, (4, 4) block

__device__ __forceinline__ unsigned char abs_s(char a) {
    return a < 0 ? -a : a;
}

__device__ __forceinline__ unsigned short sad_kernel(const char* ref_frame, const short* mv, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    unsigned short s = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int ref_x = x - mv[0] + j;
            int ref_y = y - mv[1] + i;

            if (ref_x >= 0 && ref_x < 16 && ref_y >= 0 && ref_y < 16) {
                s += abs_s(ref_frame[(ref_y * stride) + ref_x]);
            }
        }
    }
    return s;
}

extern "C" __global__ void kernel_entry(const char* ref_frame, const short* mv, unsigned short* sad, int stride) {
    unsigned short local_sad = sad_kernel(ref_frame, mv, stride);
    __shared__ unsigned short shared_sad[16];
    int idx = threadIdx.x + threadIdx.y * blockDim.x;
    shared_sad[idx] = local_sad;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_sad[idx] += shared_sad[idx + s];
        }
    }

    __syncthreads(); // Missing synchronization barrier here

    if (idx == 0) {
        sad[blockIdx.y * gridDim.x + blockIdx.x] = shared_sad[0];
    }
}
